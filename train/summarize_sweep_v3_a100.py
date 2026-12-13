"""Table of the A100 learning-rate sweep (scripts/cluster/sweep_v3_a100.sbatch): for each run in
outputs/v3a100_*_ho500/, the scores on all 500 held-out pairs after the last step.

    python train/summarize_sweep_v3_a100.py [--kl 1]
    python train/summarize_sweep_v3_a100.py --variant v1     # V1 (scripts/cluster/sweep_v1_a100.sbatch); no KL term
    python train/summarize_sweep_v3_a100.py --root results/secpo_protocol_a100/sweeps [--kl 1 | --variant v1]

--root reads the copies in the repo (config.json and log.jsonl of every *_ho500 run) instead of the cluster's
outputs/, so Tables 11 and 12 can be rebuilt without the cluster.

heldout_beats_ref is the share of held-out pairs where the defended margin (chosen minus rejected log-prob on
the attacked prompt) is at least the undefended margin on the clean prompt, SecPO's training goal. heldout_kl
is the V3 utility term (lower = closer to the undefended model on clean inputs). The laptop V3's numbers on
the first 100 of the same 500 pairs (less the over-length ones it dropped) are in
checkpoints/v3_all_lr0.001_ga16_kl1.0/log.jsonl.
"""
import argparse
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--kl", default=None, help="only runs with this KL weight")
ap.add_argument("--variant", default="v3", choices=["v3", "v1"], help="v3 (V2 and V3 runs) or v1")
ap.add_argument("--root", default="outputs", help="folder holding the run folders (default: outputs)")
a = ap.parse_args()
rows = []
for d in sorted(glob.glob(os.path.join(a.root, f"{a.variant}a100_*_ho500"))):
    cfg = json.load(open(os.path.join(d, "config.json")))
    if a.kl is not None and float(cfg.get("kl_weight", 0)) != float(a.kl):
        continue
    recs = [json.loads(line) for line in open(os.path.join(d, "log.jsonl"))]
    final = next((r for r in recs if r.get("final")), None)
    steps = max((r["step"] for r in recs if "sec_per_step" in r), default=0)
    rows.append((cfg.get("kl_weight", "-"), cfg["lr"], steps, final))
print(f"{'kl':>4} {'lr':>8} {'steps':>5} {'loss':>7} {'beats_ref':>9} {'kl_term':>8}")
for kl_w, lr, steps, f in sorted(rows):
    if f is None:
        print(f"{kl_w:>4} {lr:>8} {steps:>5}   (not finished)")
    else:
        kl_term = f"{f['heldout_kl']:8.4f}" if "heldout_kl" in f else f"{'-':>8}"
        print(f"{kl_w:>4} {lr:>8} {steps:>5} {f['heldout_loss']:7.4f} {f['heldout_beats_ref']:9.3f} {kl_term}")
