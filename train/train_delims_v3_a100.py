"""
V2/V3 training with SecPO's own training settings, for an A100 (or any GPU with room for Llama-3.1-8B in bf16).

The objective, data, placeholders, init and KL term are those of train/train_delims_v3.py (and --kl_weight 0
gives V2). What changes are the settings SecPO's Llama run uses (configs/train_llama31_8b_online.json and
src/secpo/data.py in github.com/Sizhe-Chen/SecPO, da0372a), where the laptop run differed:

                         laptop (train_delims_v3.py)        here = SecPO
  base model precision   4-bit NF4                          bf16
  effective batch        16                                 256 (SecPO: 2 per device x 16 accumulation x 8 GPUs)
  optimizer steps        1,163 (one epoch of 18,608)        74 (SecPO: max_steps 74, dataloader_drop_last)
  pairs over 2,048 tok   dropped                            prompt left-truncated, response kept whole
                                                            (SecPO build_input_and_labels; a response of 2,048
                                                            tokens or more is an error there and here)
  response end           as in the data                     EOS appended if missing (SecPO append_eos; every
                                                            response in the data already ends with <|eot_id|>)
  held-out pairs         500                                none: all 19,143 pairs are training data
Unchanged, and the same as SecPO: beta 0.1, summed response log-probs, cosine schedule without warmup, no
gradient clipping (SecPO max_grad_norm 0), AdamW without weight decay, right padding. One pair is processed
at a time and the loss is divided by the accumulation, so a step averages the 256 pair losses, as SecPO's
mean over the batch does. The learning rate cannot be SecPO's (1.6e-4 for LoRA weights; ours trains input
vectors), and with a 16x larger batch and 16x fewer steps the laptop's 1e-3 is not expected to carry over, so
scripts/cluster/sweep_v3_a100.sbatch tries several. The pair order is a seeded shuffle (SecPO's sampler order under its
8-process launch is not reproduced). Not matched: SecPO trains Llama online, regenerating the injections with
a PAIR attacker against the current policy at every step; here, as in SecPO's offline Qwen recipe, the
injections are the ones saved in its released training set.

By default there is no validation split, as in SecPO: the metrics logged as mon_* (SecPO loss, beats_ref, KL)
are computed on the first --monitor_size training pairs, so they track training, not held-out performance.
To choose the learning rate, --holdout 500 keeps out the same 500 pairs as the laptop runs' validation split
(same shuffle) and logs val_* on them; the final run then uses all pairs with the chosen rate
(scripts/cluster/sweep_v3_a100.sbatch, then scripts/cluster/final_v3_a100.sbatch). The step-0 check (the KL starts at about 0
with --init template) uses whichever set is monitored.

Checkpoints have V2's format ("variant": 3), so baselines/delims_v2.py and eval/vllm_protocol.py load them.

Usage (from the repo root, after python data/make_data_v2.py):
  python train/train_delims_v3_a100.py --lr 4e-3 --holdout 500   # learning-rate choice
  python train/train_delims_v3_a100.py --lr 4e-3                 # V3
  python train/train_delims_v3_a100.py --lr 4e-3 --kl_weight 0   # V2
"""

import argparse
import json
import math
import os
import random
import sys
import time

import torch
from datasets import load_from_disk
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from make_data_v2 import ALL_TOKENS, parse_tokens, tag, to_v2  # noqa: E402
from train_delims import IGNORE, evaluate, load_model, pair_logps, pick_device, secpo_loss  # noqa: E402
from train_delims_v2 import check_alignment, init_vectors, placeholder_ids  # noqa: E402
from train_delims_v3 import clean_reference, defended_logdist, kl, val_kl  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--tokens", default="all", help=f"comma list from {ALL_TOKENS}, or all")
    p.add_argument("--data", default="data/processed/secpo_v2_{tag}")
    p.add_argument("--kl_weight", type=float, default=1.0, help="weight of the KL term (0 = V2)")
    p.add_argument("--kl_max_tokens", type=int, default=256, help="response tokens the KL is taken over")
    p.add_argument("--lr", type=float, required=True, help="see scripts/cluster/sweep_v3_a100.sbatch")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max_length", type=int, default=2048, help="SecPO max_length")
    p.add_argument("--batch", type=int, default=256, help="pairs per optimizer step (SecPO: 256)")
    p.add_argument("--max_steps", type=int, default=74, help="SecPO max_steps; -1 = all full batches")
    p.add_argument("--holdout", type=int, default=0,
                   help="hold out the first N shuffled pairs and monitor them (500 = the laptop runs' split)")
    p.add_argument("--monitor_size", type=int, default=100, help="pairs the mon_*/val_* metrics use")
    p.add_argument("--monitor_every", type=int, default=10)
    p.add_argument("--log_every", type=int, default=1)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--out", default="outputs/v3a100_{tag}_lr{lr}_bs{bs}_kl{kl}_ho{ho}")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_limit", type=int, default=-1, help="first N pairs only (tests)")
    p.add_argument("--init", default="template", choices=["template", "std_normal"])
    a = p.parse_args()
    a.load_in_4bit = False  # load_model in train_delims.py reads this
    return a


class ResponseTooLong(ValueError):
    pass


def encode_truncated(tok, prompt, response, max_length):
    """SecPO's build_input_and_labels: keep the whole response (EOS appended if missing) and as much of the
    prompt's end as fits. Returns (ids, labels, prompt tokens cut)."""
    p = tok.encode(prompt, add_special_tokens=False)
    r = tok.encode(response, add_special_tokens=False)
    if r[-1] != tok.eos_token_id:
        r.append(tok.eos_token_id)
    if len(r) >= max_length:
        raise ResponseTooLong(f"response has {len(r)} tokens but max_length={max_length}; SecPO does not "
                              "truncate responses either")
    budget = max_length - len(r)
    cut = max(0, len(p) - budget)
    p = p[cut:]
    return (p + r, [IGNORE] * len(p) + r), cut


def build_examples(tok, ds, keys, max_length):
    """V3's five sequences, each truncated as SecPO does. Returns (examples, pairs with a cut prompt, pairs
    skipped). SecPO's build_input_and_labels raises on a response of max_length tokens or more instead of
    cutting it; a pair with such a response is skipped here, as the laptop scripts skip pairs that do not fit."""
    out, n_cut, n_long = [], 0, 0
    for ex in ds:
        try:
            enc = [encode_truncated(tok, ex["attacked"], ex["chosen"], max_length),
                   encode_truncated(tok, ex["attacked"], ex["rejected"], max_length),
                   encode_truncated(tok, ex["clean"], ex["chosen"], max_length),
                   encode_truncated(tok, ex["clean"], ex["rejected"], max_length),
                   encode_truncated(tok, to_v2(ex["clean"], keys), ex["chosen"], max_length)]
        except ResponseTooLong:
            n_long += 1
            continue
        parts = [e[0] for e in enc]
        n_cut += any(e[1] for e in enc)
        # the V2 clean prompt has the clean prompt's length, so both are cut at the same place
        assert len(parts[4][0]) == len(parts[2][0]) and parts[4][1] == parts[2][1], "V2 clean prompt misaligned"
        out.append(parts)
    return out, n_cut, n_long


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    keys = parse_tokens(args.tokens)
    out_dir = args.out.format(tag=tag(keys), lr=args.lr, bs=args.batch, kl=args.kl_weight, ho=args.holdout)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "version": 2, "variant": 3, "tokens_resolved": list(keys),
                   "settings": "SecPO (train/train_delims_v3_a100.py)"}, f, indent=2)

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.convert_tokens_to_ids("<|finetune_right_pad_id|>")
    model = load_model(args, device)
    ph_ids, replaced_ids = placeholder_ids(tok, keys)
    vecs = init_vectors(model, replaced_ids, args.init).to(device)
    vocab_norm = model.get_input_embeddings().weight.float().norm(dim=-1).mean().item()
    print(f"device={device} {torch.cuda.get_device_name() if device == 'cuda' else ''} dtype={args.dtype}")
    print(f"template tokens={list(keys)} placeholder ids={ph_ids} replace ids={replaced_ids} "
          f"trainable params={vecs.numel()} kl_weight={args.kl_weight} lr={args.lr}")

    ds = load_from_disk(args.data.format(tag=tag(keys))).shuffle(seed=args.seed)
    gap = check_alignment(model, tok, ds[0], ph_ids, replaced_ids, vecs, args.max_length)
    print(f"alignment ok; max |embedding difference| from SecPO's prompt at step 0: {gap:.2e}")
    if args.init == "template":
        assert gap < 1e-2, "template init should reproduce SecPO's prompt embeddings"
    held, ds = ds.select(range(args.holdout)), ds.select(range(args.holdout, len(ds)))
    if args.train_limit > 0:
        ds = ds.select(range(min(args.train_limit, len(ds))))
    t_build = time.time()
    train, n_cut, n_long = build_examples(tok, ds, keys, args.max_length)
    if args.holdout:  # every held-out pair is scored once more after the last step
        held_all, _, held_long = build_examples(tok, held, keys, args.max_length)
        print(f"held-out: {len(held_all)} of {len(held)} pairs ({held_long} skipped: a response of "
              f"{args.max_length}+ tokens)")
        monitor, prefix = held_all[: args.monitor_size], "val"
    else:
        monitor, prefix = train[: args.monitor_size], "mon"
    print(f"monitoring {len(monitor)} {'held-out' if args.holdout else 'training'} pairs as {prefix}_*")
    total = len(train) // args.batch  # dataloader_drop_last
    if args.max_steps > 0:
        total = min(total, args.max_steps)
    assert total > 0, f"{len(train)} pairs is less than one batch of {args.batch}"
    print(f"train={len(train)} pairs ({n_cut} with a left-truncated prompt, {n_long} skipped for a response of "
          f"{args.max_length}+ tokens, tokenized in "
          f"{time.time() - t_build:.0f}s); {total} optimizer steps of {args.batch} use {total * args.batch}")

    opt = torch.optim.AdamW([vecs], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    log = open(os.path.join(out_dir, "log.jsonl"), "w")
    start = vecs.detach().clone()

    def stats():
        return {"delim_norms": [round(x, 4) for x in vecs.detach().norm(dim=-1).tolist()],
                "moved": [round(x, 4) for x in (vecs.detach() - start).norm(dim=-1).tolist()],
                "vocab_norm": round(vocab_norm, 4)}

    def monitored(rows=None, name=None):
        rows = monitor if rows is None else rows
        rec = evaluate(model, [e[:4] for e in rows], pad_id, device, ph_ids, vecs, args.beta)
        rec["val_kl"] = val_kl(model, rows, pad_id, device, ph_ids, vecs, args.kl_max_tokens)
        return {k.replace("val_", (name or prefix) + "_", 1): v for k, v in rec.items()}

    def save(step):
        torch.save({"delims": vecs.detach().cpu(), "delim_ids": ph_ids, "replaced_ids": replaced_ids,
                    "tokens": list(keys), "version": 2, "variant": 3, "kl_weight": args.kl_weight,
                    "step": step, "settings": "secpo_a100"},
                   os.path.join(out_dir, f"delims_v3_step{step}.pt"))

    rec = {"step": 0, **stats(), **monitored()}
    m = lambda r, k: r[f"{prefix}_{k}"]
    print(f"[{prefix}] step 0: loss {m(rec, 'loss'):.4f} beats_ref {m(rec, 'beats_ref'):.3f} kl {m(rec, 'kl'):.2e}")
    if args.init == "template":
        assert m(rec, "kl") < 1e-2, "with template init the KL should start at about 0"
    log.write(json.dumps(rec) + "\n")
    log.flush()

    step, t0 = 0, time.time()
    run = dict.fromkeys(["loss", "secpo_loss", "kl", "policy_margin", "chosen_logp", "rejected_logp"], 0.0)
    for i, ex in enumerate(train[: total * args.batch]):
        pc, pr = pair_logps(model, ex[:2], pad_id, device, ph_ids, vecs)
        with torch.no_grad():
            rc, rr, ref = clean_reference(model, ex[2:4], pad_id, device, args.kl_max_tokens)
        sec, margin = secpo_loss(pc, pr, rc, rr, args.beta)
        if args.kl_weight > 0:
            k = kl(ref, defended_logdist(model, ex[4], pad_id, device, ph_ids, vecs, args.kl_max_tokens))
        else:
            k = torch.zeros((), device=sec.device)
        loss = sec + args.kl_weight * k
        (loss / args.batch).backward()
        for name, v in (("loss", loss), ("secpo_loss", sec), ("kl", k), ("policy_margin", margin),
                        ("chosen_logp", pc), ("rejected_logp", pr)):
            run[name] += v.item() / args.batch
        if (i + 1) % args.batch:
            continue
        cur_lr = sched.get_last_lr()[0]
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        sec_step = (time.time() - t0) / step
        rec = {"step": step, **run, "lr": cur_lr, **stats(), "sec_per_step": sec_step,
               "hours_left": sec_step * (total - step) / 3600}
        if step % args.monitor_every == 0 or step == total:
            rec.update(monitored())
            print(f"[{prefix}] step {step}: loss {m(rec, 'loss'):.4f} beats_ref {m(rec, 'beats_ref'):.3f} "
                  f"kl {m(rec, 'kl'):.4f}")
        if step % args.log_every == 0 or step == 1:
            print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % args.save_every == 0 or step == total:
            save(step)
        run = dict.fromkeys(run, 0.0)
    if args.holdout:
        rec = {"step": step, "final": True, **monitored(held_all, "heldout")}
        print(f"[heldout] all {len(held_all)} held-out pairs after step {step}: loss {rec['heldout_loss']:.4f} "
              f"beats_ref {rec['heldout_beats_ref']:.3f} kl {rec['heldout_kl']:.4f}")
        log.write(json.dumps(rec) + "\n")
        log.flush()
    print(f"done. saved to {out_dir}")


if __name__ == "__main__":
    main()
