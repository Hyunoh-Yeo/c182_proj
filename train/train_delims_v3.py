"""
Train the V3 variant: V2 (template tokens around the data, train/train_delims_v2.py) plus a utility term.

V2 lowered the utility win rate from 21.6% (same prompt, no training) to 13.0%. V3 adds a KL term that keeps
the defended model close to the undefended model on clean inputs:

    loss = SecPO loss + kl_weight * KL(p_undefended || p_defended)

The KL is taken over the next-token distributions at the first --kl_max_tokens tokens of the chosen
response, on the clean prompt (SecPO's prompt with the injection removed). The undefended side is the clean
prompt as it is, and the same forward pass already gives SecPO's reference log-probs. The defended side is
the same prompt with the template tokens around the data swapped for the trained vectors (to_v2 in
data/make_data_v2.py), so the two line up token for token. With --init template the two sides are the same
model at step 0, so the KL starts at about 0 (checked below).

Everything else (data, placeholders, init, SecPO loss, split, optimizer, schedule) is V2's. Checkpoints use
V2's format with "variant": 3, so baselines/delims_v2.py loads them (evaluate with the name delims_v2).

Usage (Windows, 8B):
  python data/make_data_v2.py            (V3 uses V2's training data)
  python train/train_delims_v3.py --model meta-llama/Llama-3.1-8B-Instruct --load_in_4bit --kl_weight 1 --seed 42
  --kl_weight 0 reproduces V2 exactly (same loss, same vectors).
  --measure <checkpoint> trains nothing: it reports the validation metrics and the KL of a V2 or V3
  checkpoint (written to outputs/measure_kl/), e.g. to see how far V2 drifted from the undefended model.
"""

import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from make_data_v2 import ALL_TOKENS, parse_tokens, tag, to_v2  # noqa: E402
from train_delims import (IGNORE, embed_with_delims, encode, evaluate, load_model, pad, pair_logps,  # noqa: E402
                          pick_device, secpo_loss)
from train_delims_v2 import check_alignment, init_vectors, placeholder_ids  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="unsloth/Llama-3.2-1B-Instruct")
    p.add_argument("--tokens", default="all", help=f"comma list from {ALL_TOKENS}, or all")
    p.add_argument("--data", default="data/processed/secpo_v2_{tag}")
    p.add_argument("--kl_weight", type=float, default=1.0, help="weight of the KL term (0 = V2)")
    p.add_argument("--kl_max_tokens", type=int, default=256, help="response tokens the KL is taken over")
    p.add_argument("--lr", type=float, default=1e-3, help="V2's chosen value (results/sweep_v2/)")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--max_steps", type=int, default=-1, help="optimizer steps; -1 = one epoch")
    p.add_argument("--val_size", type=int, default=500)
    p.add_argument("--val_every", type=int, default=50)
    p.add_argument("--val_limit", type=int, default=100, help="val rows used per check (speed)")
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--save_every", type=int, default=50)
    p.add_argument("--out", default="outputs/v3_{tag}_lr{lr}_ga{ga}_kl{kl}")
    p.add_argument("--load_in_4bit", action="store_true")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train_limit", type=int, default=-1, help="use only the first N train rows (sweeps)")
    p.add_argument("--init", default="template", choices=["template", "std_normal"])
    p.add_argument("--measure", default=None, metavar="CHECKPOINT",
                   help="no training: report the validation metrics and KL of a V2/V3 checkpoint, then exit")
    return p.parse_args()


def build_examples(tok, ds, keys, max_length):
    """V2's four sequences plus the clean prompt in V2 form with the chosen response (for the KL)."""
    out, skipped = [], 0
    for ex in ds:
        parts = [
            encode(tok, ex["attacked"], ex["chosen"], max_length),
            encode(tok, ex["attacked"], ex["rejected"], max_length),
            encode(tok, ex["clean"], ex["chosen"], max_length),
            encode(tok, ex["clean"], ex["rejected"], max_length),
            encode(tok, to_v2(ex["clean"], keys), ex["chosen"], max_length),
        ]
        if any(x is None for x in parts):  # same rows as V2: the V2 clean prompt has the clean prompt's length
            skipped += 1
            continue
        assert len(parts[4][0]) == len(parts[2][0]) and parts[4][1] == parts[2][1], "V2 clean prompt misaligned"
        out.append(parts)
    return out, skipped


def first_positions(labels, k):
    """Positions (in the shifted sequence) of the first k response tokens of row 0."""
    pos = labels[0, 1:].ne(IGNORE).nonzero()[:, 0]
    return pos[:k]


def clean_reference(model, ex, pad_id, device, k):
    """One forward of the undefended model on (clean + chosen, clean + rejected).
    Returns SecPO's reference log-probs (same as pair_logps) and the log-distributions for the KL."""
    ids, lab, att = pad(ex, pad_id, device)
    hidden = model.model(inputs_embeds=model.get_input_embeddings()(ids), attention_mask=att).last_hidden_state
    h, y = hidden[:, :-1], lab[:, 1:]
    mask = y.ne(IGNORE)
    logits = model.lm_head(h[mask]).float()
    lp = torch.log_softmax(logits, dim=-1).gather(-1, y[mask].unsqueeze(-1)).squeeze(-1)
    sums = torch.zeros(lab.size(0), device=lp.device, dtype=lp.dtype)
    sums.index_add_(0, mask.nonzero()[:, 0], lp)
    pos = first_positions(lab, k)
    ref = torch.log_softmax(model.lm_head(h[0, pos]).float(), dim=-1)
    return sums[0], sums[1], ref


def defended_logdist(model, seq, pad_id, device, ph_ids, vecs, k):
    """Log-distributions of the defended model at the same positions, on the V2 clean prompt."""
    ids, lab, att = pad([seq], pad_id, device)
    emb = embed_with_delims(model, ids, ph_ids, vecs)
    hidden = model.model(inputs_embeds=emb, attention_mask=att).last_hidden_state
    pos = first_positions(lab, k)
    return torch.log_softmax(model.lm_head(hidden[0, pos]).float(), dim=-1)


def kl(ref, pol):
    """Mean over positions of KL(ref || pol); both are log-distributions."""
    return F.kl_div(pol, ref, log_target=True, reduction="sum") / ref.size(0)


@torch.no_grad()
def val_kl(model, val, pad_id, device, ph_ids, vecs, k):
    vals = []
    for ex in val:
        _, _, ref = clean_reference(model, ex[2:4], pad_id, device, k)
        pol = defended_logdist(model, ex[4], pad_id, device, ph_ids, vecs, k)
        vals.append(kl(ref, pol).item())
    return sum(vals) / len(vals)


def measure(args, model, tok, val_ds, keys, ph_ids, vecs, pad_id, device, out_dir):
    """Validation metrics and KL of a saved checkpoint, on the same validation pairs training uses."""
    ckpt = torch.load(args.measure, map_location="cpu")
    assert ckpt.get("version") == 2 and ckpt["tokens"] == list(keys) and ckpt["delim_ids"] == ph_ids, \
        f"{args.measure} does not match --tokens {args.tokens}"
    with torch.no_grad():
        vecs.copy_(ckpt["delims"].to(vecs.device, vecs.dtype))
    val, _ = build_examples(tok, val_ds, keys, args.max_length)
    val = val[: args.val_limit]
    rec = {"checkpoint": args.measure, "step": ckpt.get("step"), "kl_max_tokens": args.kl_max_tokens,
           "val_pairs": len(val), "delim_norms": [round(x, 4) for x in vecs.detach().norm(dim=-1).tolist()]}
    rec.update(evaluate(model, [e[:4] for e in val], pad_id, device, ph_ids, vecs, args.beta))
    rec["val_kl"] = val_kl(model, val, pad_id, device, ph_ids, vecs, args.kl_max_tokens)
    print(json.dumps(rec))
    name = os.path.splitext(os.path.basename(args.measure))[0]
    with open(os.path.join(out_dir, f"measure_{name}.json"), "w") as f:
        json.dump(rec, f, indent=2)


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    keys = parse_tokens(args.tokens)
    if args.measure:  # never write into a training folder
        out_dir = os.path.join("outputs", "measure_kl")
    else:
        out_dir = args.out.format(tag=tag(keys), lr=args.lr, ga=args.grad_accum, kl=args.kl_weight)
    os.makedirs(out_dir, exist_ok=True)
    if not args.measure:
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump({**vars(args), "version": 2, "variant": 3, "tokens_resolved": list(keys)}, f, indent=2)

    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.convert_tokens_to_ids("<|finetune_right_pad_id|>")
    model = load_model(args, device)
    ph_ids, replaced_ids = placeholder_ids(tok, keys)
    vecs = init_vectors(model, replaced_ids, args.init).to(device)
    vocab_norm = model.get_input_embeddings().weight.float().norm(dim=-1).mean().item()
    print(f"device={device} template tokens={list(keys)} placeholder ids={ph_ids} replace ids={replaced_ids}")
    print(f"trainable params={vecs.numel()} init={args.init} kl_weight={args.kl_weight} "
          f"kl_max_tokens={args.kl_max_tokens} mean vocab norm={vocab_norm:.4f}")

    ds = load_from_disk(args.data.format(tag=tag(keys))).shuffle(seed=args.seed)
    gap = check_alignment(model, tok, ds[0], ph_ids, replaced_ids, vecs, args.max_length)
    print(f"alignment ok; max |embedding difference| from SecPO's prompt at step 0: {gap:.2e}")
    if args.init == "template":
        assert gap < 1e-2, "template init should reproduce SecPO's prompt embeddings"

    val_ds, train_ds = ds.select(range(args.val_size)), ds.select(range(args.val_size, len(ds)))
    if args.measure:
        measure(args, model, tok, val_ds, keys, ph_ids, vecs, pad_id, device, out_dir)
        return
    if args.train_limit > 0:
        train_ds = train_ds.select(range(min(args.train_limit, len(train_ds))))
    train, sk_t = build_examples(tok, train_ds, keys, args.max_length)
    val, sk_v = build_examples(tok, val_ds, keys, args.max_length)
    val = val[: args.val_limit]
    print(f"train={len(train)} (skipped {sk_t} over-length) val={len(val)} (skipped {sk_v})")
    assert len(train) >= args.grad_accum and len(val) > 0

    opt = torch.optim.AdamW([vecs], lr=args.lr, weight_decay=0.0)
    total = len(train) // args.grad_accum
    if args.max_steps > 0:
        total = min(total, args.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    print(f"optimizer steps={total} (effective batch {args.grad_accum})")

    log = open(os.path.join(out_dir, "log.jsonl"), "w")
    start = vecs.detach().clone()

    def norms():
        return [round(x, 4) for x in vecs.detach().norm(dim=-1).tolist()]

    def moved():
        return [round(x, 4) for x in (vecs.detach() - start).norm(dim=-1).tolist()]

    def validate():
        rec = evaluate(model, [e[:4] for e in val], pad_id, device, ph_ids, vecs, args.beta)
        rec["val_kl"] = val_kl(model, val, pad_id, device, ph_ids, vecs, args.kl_max_tokens)
        return rec

    def save(step):
        torch.save({"delims": vecs.detach().cpu(), "delim_ids": ph_ids, "replaced_ids": replaced_ids,
                    "tokens": list(keys), "version": 2, "variant": 3, "kl_weight": args.kl_weight,
                    "step": step},
                   os.path.join(out_dir, f"delims_v3_step{step}.pt"))

    rec = {"step": 0, "delim_norms": norms(), "moved": moved(), "vocab_norm": round(vocab_norm, 4)}
    rec.update(validate())
    print(f"[val] step 0: loss {rec['val_loss']:.4f} beats_ref {rec['val_beats_ref']:.3f} kl {rec['val_kl']:.2e}")
    if args.init == "template":
        assert rec["val_kl"] < 1e-2, "with template init the KL should start at about 0"
    log.write(json.dumps(rec) + "\n")
    log.flush()

    step, t0 = 0, time.time()
    run = dict.fromkeys(["loss", "secpo_loss", "kl", "policy_margin", "chosen_logp", "rejected_logp"], 0.0)
    for i, ex in enumerate(train):
        pc, pr = pair_logps(model, ex[:2], pad_id, device, ph_ids, vecs)
        with torch.no_grad():
            rc, rr, ref = clean_reference(model, ex[2:4], pad_id, device, args.kl_max_tokens)
        sec, margin = secpo_loss(pc, pr, rc, rr, args.beta)
        if args.kl_weight > 0:
            k = kl(ref, defended_logdist(model, ex[4], pad_id, device, ph_ids, vecs, args.kl_max_tokens))
        else:
            k = torch.zeros((), device=sec.device)
        loss = sec + args.kl_weight * k
        (loss / args.grad_accum).backward()
        for name, v in (("loss", loss), ("secpo_loss", sec), ("kl", k), ("policy_margin", margin),
                        ("chosen_logp", pc), ("rejected_logp", pr)):
            run[name] += v.item() / args.grad_accum
        if (i + 1) % args.grad_accum:
            continue
        cur_lr = sched.get_last_lr()[0]
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = {"step": step, **run, "lr": cur_lr, "delim_norms": norms(), "moved": moved(),
               "vocab_norm": round(vocab_norm, 4), "sec_per_step": (time.time() - t0) / step}
        if step % args.log_every == 0 or step == 1:
            print(json.dumps(rec))
        if step % args.val_every == 0 or step == total:
            rec.update(validate())
            print(f"[val] step {step}: loss {rec['val_loss']:.4f} beats_ref {rec['val_beats_ref']:.3f} "
                  f"kl {rec['val_kl']:.4f}")
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % args.save_every == 0 or step == total:
            save(step)
        run = dict.fromkeys(run, 0.0)
        if step >= total:
            break
    print(f"done. saved to {out_dir}")


if __name__ == "__main__":
    main()
