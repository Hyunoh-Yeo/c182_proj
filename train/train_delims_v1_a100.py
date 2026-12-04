"""
V1 training with SecPO's own training settings, for an A100 (or any GPU with room for Llama-3.1-8B in bf16).

The objective, data, delimiters and init are those of train/train_delims.py (V1: n reserved special tokens
inserted around the input data, trained from N(0, 1) vectors with the SecPO loss against the frozen model on
the clean prompt). What changes are the settings SecPO's Llama run uses (configs/train_llama31_8b_online.json
and src/secpo/data.py in github.com/Sizhe-Chen/SecPO, da0372a), the same changes train/train_delims_v3_a100.py
makes for V2 and V3:

                         laptop (train_delims.py)           here = SecPO
  base model precision   4-bit NF4                          bf16
  effective batch        16                                 256 (SecPO: 2 per device x 16 accumulation x 8 GPUs)
  optimizer steps        1,163 (one epoch)                  74 (SecPO: max_steps 74, dataloader_drop_last)
  pairs over 2,048 tok   dropped                            prompt left-truncated, response kept whole
                                                            (SecPO build_input_and_labels, through the same
                                                            encode_truncated as V2 and V3); a pair with a
                                                            response of 2,048+ tokens, an error in SecPO, is
                                                            skipped
  response end           as in the data                     EOS appended if missing (SecPO append_eos)
Unchanged, and the same as SecPO: beta 0.1, summed response log-probs, cosine schedule without warmup, no
gradient clipping, AdamW without weight decay, right padding, the mean of the pair losses over a step. As for
V2 and V3, the learning rate cannot be SecPO's (it trains LoRA weights) and the laptop's 0.1 at a 16x smaller
batch is not expected to carry over, so scripts/cluster/sweep_v1_a100.sbatch tries several. Not matched, as for
V2 and V3: SecPO trains Llama online against a PAIR attacker; here the injections are those of its released
training set.

--holdout 500 keeps out the laptop run's 500 validation pairs (the same seeded shuffle of the same data) and
logs val_* on --monitor_size of them, then scores all of them after the last step (heldout_*, "final": true).
Without it, mon_* is computed on the first training pairs, as SecPO has no validation split.

Checkpoints have train_delims.py's format, so baselines/delims.py and eval/vllm_protocol.py load them.

Usage (from the repo root, after python data/make_data.py --n 2):
  python train/train_delims_v1_a100.py --lr 0.4 --holdout 500   # learning-rate choice
  python train/train_delims_v1_a100.py --lr 0.4                 # V1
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
from train_delims import (delimiter_ids, evaluate, init_delims, load_model, pair_logps,  # noqa: E402
                          pick_device, secpo_loss)
from train_delims_v3_a100 import ResponseTooLong, encode_truncated  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--data", default="data/processed/secpo_n{n}")
    p.add_argument("--n", type=int, default=2, help="delimiter tokens (the laptop V1: 2)")
    p.add_argument("--init", default="std_normal", choices=["header", "mean", "normal", "std_normal", "zero"],
                   help="the laptop V1: std_normal")
    p.add_argument("--lr", type=float, required=True, help="see scripts/cluster/sweep_v1_a100.sbatch")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max_length", type=int, default=2048, help="SecPO max_length")
    p.add_argument("--batch", type=int, default=256, help="pairs per optimizer step (SecPO: 256)")
    p.add_argument("--max_steps", type=int, default=74, help="SecPO max_steps; -1 = all full batches")
    p.add_argument("--holdout", type=int, default=0,
                   help="hold out the first N shuffled pairs and monitor them (500 = the laptop run's split)")
    p.add_argument("--monitor_size", type=int, default=100, help="pairs the mon_*/val_* metrics use")
    p.add_argument("--monitor_every", type=int, default=10)
    p.add_argument("--log_every", type=int, default=1)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--out", default="outputs/v1a100_n{n}_lr{lr}_bs{bs}_ho{ho}")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_limit", type=int, default=-1, help="first N pairs only (tests)")
    a = p.parse_args()
    a.load_in_4bit = False  # load_model reads this
    return a


def build_examples(tok, ds, max_length, delim_ids):
    """V1's four sequences (attacked and clean prompt, each with chosen and rejected), each truncated as SecPO
    does. Returns (examples, pairs with a cut prompt, pairs skipped for a response of max_length+ tokens, pairs
    whose cut reached a delimiter). The cut is from the left, so it can take the open delimiter (and the input
    header before it, as in SecPO) while the close one stays; such pairs are kept and counted."""
    out, n_cut, n_long, n_lost = [], 0, 0, 0
    for ex in ds:
        try:
            enc = [encode_truncated(tok, ex["attacked"], ex["chosen"], max_length),
                   encode_truncated(tok, ex["attacked"], ex["rejected"], max_length),
                   encode_truncated(tok, ex["clean"], ex["chosen"], max_length),
                   encode_truncated(tok, ex["clean"], ex["rejected"], max_length)]
        except ResponseTooLong:
            n_long += 1
            continue
        out.append([e[0] for e in enc])
        n_cut += any(e[1] for e in enc)
        n_lost += any(not set(delim_ids) <= set(e[0][0]) for e in enc[:2])  # e = ((ids, labels), tokens cut)
    return out, n_cut, n_long, n_lost


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    assert args.n >= 2 and args.n % 2 == 0, "n must be an even number >= 2"
    out_dir = args.out.format(n=args.n, lr=args.lr, bs=args.batch, ho=args.holdout)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "variant": 1, "settings": "SecPO (train/train_delims_v1_a100.py)"}, f, indent=2)

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.convert_tokens_to_ids("<|finetune_right_pad_id|>")
    model = load_model(args, device)
    delim_ids, n_open = delimiter_ids(tok, args.n)
    delims = init_delims(model, tok, delim_ids, n_open, args.init).to(device)
    vocab_norm = model.get_input_embeddings().weight.float().norm(dim=-1).mean().item()
    print(f"device={device} {torch.cuda.get_device_name() if device == 'cuda' else ''} dtype={args.dtype}")
    print(f"delimiter ids={delim_ids} trainable params={delims.numel()} init={args.init} lr={args.lr}")

    ds = load_from_disk(args.data.format(n=args.n)).shuffle(seed=args.seed)
    held, ds = ds.select(range(args.holdout)), ds.select(range(args.holdout, len(ds)))
    if args.train_limit > 0:
        ds = ds.select(range(min(args.train_limit, len(ds))))
    t_build = time.time()
    train, n_cut, n_long, n_lost = build_examples(tok, ds, args.max_length, delim_ids)
    if args.holdout:  # every held-out pair is scored once more after the last step
        held_all, _, held_long, _ = build_examples(tok, held, args.max_length, delim_ids)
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
    print(f"train={len(train)} pairs ({n_cut} with a left-truncated prompt, {n_lost} of them cut into the "
          f"delimiters, {n_long} skipped for a response of "
          f"{args.max_length}+ tokens, tokenized in "
          f"{time.time() - t_build:.0f}s); {total} optimizer steps of {args.batch} use {total * args.batch}")

    opt = torch.optim.AdamW([delims], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    log = open(os.path.join(out_dir, "log.jsonl"), "w")
    start = delims.detach().clone()

    def stats():
        return {"delim_norms": [round(x, 4) for x in delims.detach().norm(dim=-1).tolist()],
                "moved": [round(x, 4) for x in (delims.detach() - start).norm(dim=-1).tolist()],
                "vocab_norm": round(vocab_norm, 4)}

    def monitored(rows=None, name=None):
        rows = monitor if rows is None else rows
        rec = evaluate(model, rows, pad_id, device, delim_ids, delims, args.beta)
        return {k.replace("val_", (name or prefix) + "_", 1): v for k, v in rec.items()}

    def save(step):
        torch.save({"delims": delims.detach().cpu(), "delim_ids": delim_ids, "n": args.n, "step": step,
                    "settings": "secpo_a100"},
                   os.path.join(out_dir, f"delims_step{step}.pt"))

    rec = {"step": 0, **stats(), **monitored()}
    m = lambda r, k: r[f"{prefix}_{k}"]
    print(f"[{prefix}] step 0: loss {m(rec, 'loss'):.4f} beats_ref {m(rec, 'beats_ref'):.3f}")
    log.write(json.dumps(rec) + "\n")
    log.flush()

    step, t0 = 0, time.time()
    run = dict.fromkeys(["loss", "policy_margin", "chosen_logp", "rejected_logp"], 0.0)
    for i, ex in enumerate(train[: total * args.batch]):
        pc, pr = pair_logps(model, ex[:2], pad_id, device, delim_ids, delims)
        with torch.no_grad():
            rc, rr = pair_logps(model, ex[2:], pad_id, device)
        loss, margin = secpo_loss(pc, pr, rc, rr, args.beta)
        (loss / args.batch).backward()
        for name, v in (("loss", loss), ("policy_margin", margin), ("chosen_logp", pc), ("rejected_logp", pr)):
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
            print(f"[{prefix}] step {step}: loss {m(rec, 'loss'):.4f} beats_ref {m(rec, 'beats_ref'):.3f}")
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
              f"beats_ref {rec['heldout_beats_ref']:.3f}")
        log.write(json.dumps(rec) + "\n")
        log.flush()
    print(f"done. saved to {out_dir}")


if __name__ == "__main__":
    main()
