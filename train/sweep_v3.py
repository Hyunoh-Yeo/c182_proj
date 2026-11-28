"""
V3 KL-weight check (train/train_delims_v3.py), the runs summarized in results/sweep_v3/README.md.

  measure  the KL from the undefended model of V2's checkpoints, no training: the 30-step lr check
           (outputs/lrcheck_v2_all_lr0.001, from train/sweep_v2.py lr) and the full run at steps 300, 600
           and 1163. This is the scale the KL term works against (V2 = V3 with kl_weight 0).
  kl       30 steps each at kl_weight 0.1, 1 and 10, otherwise the V2 lr check's settings (lr 1e-3,
           grad_accum 16, 480 rows, 100 validation pairs), so each run compares with that V2 run
  copy     copy the logs and measurements from outputs/ (git-ignored) to results/sweep_v3/

Runs write to outputs/; they need data/processed/secpo_v2_all (python data/make_data_v2.py).
Usage: python train/sweep_v3.py measure | kl | copy
"""
import glob
import os
import shutil
import subprocess
import sys

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
COMMON = ["--model", MODEL, "--load_in_4bit", "--seed", "42"]
V2 = "checkpoints/v2_all_lr0.001_ga16_template"
MEASURE = ["outputs/lrcheck_v2_all_lr0.001/delims_v2_step29.pt"] + \
          [f"{V2}/delims_v2_step{s}.pt" for s in (300, 600, 1163)]
KL_WEIGHTS = ["0.1", "1", "10"]
SHORT = ["--lr", "1e-3", "--grad_accum", "16", "--max_steps", "30", "--train_limit", "480", "--val_every", "10"]


def train(cmd_args):
    cmd = [sys.executable, "train/train_delims_v3.py", *COMMON, *cmd_args]
    if subprocess.run(cmd).returncode != 0:
        print(f"!!! failed: {' '.join(cmd_args)}", flush=True)


def kl_out(w):
    return f"outputs/klcheck_v3_all_kl{w}"


def copy():
    dst_root = os.path.join("results", "sweep_v3")
    for w in KL_WEIGHTS:
        src = kl_out(w)
        if not os.path.exists(os.path.join(src, "log.jsonl")):
            print(f"skip kl {w}: {src}/log.jsonl not found")
            continue
        dst = os.path.join(dst_root, f"kl{w}_lr0.001_ga16_30steps")
        os.makedirs(dst, exist_ok=True)
        for f in ("config.json", "log.jsonl"):
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
        print(f"copied {src} -> {dst}")
    found = glob.glob(os.path.join("outputs", "measure_kl", "measure_*.json"))
    if found:
        dst = os.path.join(dst_root, "measure_v2")
        os.makedirs(dst, exist_ok=True)
        for f in found:
            shutil.copy(f, dst)
        print(f"copied {len(found)} measurements -> {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("measure", "kl", "copy"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "measure":
        for ckpt in MEASURE:
            print(f"=== measure {ckpt} ===", flush=True)
            train(["--measure", ckpt])
    elif sys.argv[1] == "kl":
        for w in KL_WEIGHTS:
            print(f"=== kl_weight {w} -> {kl_out(w)} ===", flush=True)
            train(["--kl_weight", w, *SHORT, "--out", kl_out(w)])
    else:
        copy()
