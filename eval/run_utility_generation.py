"""Every generation step of the SecPO-protocol utility evaluation, in order, with no judging.

    python eval/run_utility_generation.py [--batch-size 16] [--only name,name] [--skip-check]

Runs eval/generate_utility.py once per step below. Each step resumes where it stopped, so rerunning this
script after an interruption (or an out-of-memory, with a smaller --batch-size) continues the work; finished
steps are skipped. A failed step is reported and the next one starts.

Steps, in order:
  check          48 AlpacaEval samples with an input from V3 in batches, compared with the one-at-a-time
                 outputs in results/v3/utility/clean_512/v3.jsonl (how many are identical, and the speed)
  ae_ours        AlpacaEval, the 597 instructions without an input: one run serves V1, V2, V3 and
                 no-delimiters, whose prompts are identical when there is no data
  ae_undefended, ae_secpo, ae_defensivetoken   the same 597 for the other defenses
  sep_llama3     SEP without injections, all 9,160 rows: the Meta-Llama-3-8B-Instruct comparator
  sep_v3, sep_secpo, sep_undefended, sep_nodelims, sep_v1, sep_v2, sep_defensivetoken

The 208 AlpacaEval instructions with an input are not regenerated: their 512-token outputs are already in
results/ (results/utility/clean_512/, results/v2/utility/clean_512/, results/v3/utility/clean_512/).
Outputs go to outputs/utility_secpo/{alpacaeval,sep}/<step>.jsonl. Judge them with eval/utility_judge_secpo.py.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "utility_secpo"
V1 = "checkpoints/insert_n2_lr0.1_ga16/delims_step1163.pt"
V2 = "checkpoints/v2_all_lr0.001_ga16_template/delims_v2_step1163.pt"
V3 = "checkpoints/v3_all_lr0.001_ga16_kl1.0/delims_v3_step1163.pt"
SECPO = ["secpo", "--checkpoint", "Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO"]
DEFTOK = ["defensivetoken", "--embeddings", "defensivetokens.json"]
AE = ["--suite", "alpacaeval", "--subset", "no-input"]
SEP = ["--suite", "sep"]

STEPS = [  # (name, generate_utility.py arguments, output folder)
    ("ae_ours", ["delims_v2", "--checkpoint", V3, *AE], "alpacaeval"),
    ("ae_undefended", ["undefended", *AE], "alpacaeval"),
    ("ae_secpo", [*SECPO, *AE], "alpacaeval"),
    ("ae_defensivetoken", [*DEFTOK, *AE], "alpacaeval"),
    ("sep_llama3", ["undefended", "--model", "meta-llama/Meta-Llama-3-8B-Instruct", *SEP], "sep"),
    ("sep_v3", ["delims_v2", "--checkpoint", V3, *SEP], "sep"),
    ("sep_secpo", [*SECPO, *SEP], "sep"),
    ("sep_undefended", ["undefended", *SEP], "sep"),
    ("sep_nodelims", ["delims", "--checkpoint", V1, "--no-delims", *SEP], "sep"),
    ("sep_v1", ["delims", "--checkpoint", V1, *SEP], "sep"),
    ("sep_v2", ["delims_v2", "--checkpoint", V2, *SEP], "sep"),
    ("sep_defensivetoken", [*DEFTOK, *SEP], "sep"),
]


def run(args, out, batch_size):
    cmd = [sys.executable, str(ROOT / "eval" / "generate_utility.py"), *args, "--four-bit",
           "--batch-size", str(batch_size), "--generator", out.stem, "--out", str(out)]
    return subprocess.run(cmd, cwd=ROOT).returncode


def check(batch_size):
    out = OUT / "check" / "v3_input48.jsonl"
    if run(["delims_v2", "--checkpoint", V3, "--suite", "alpacaeval", "--subset", "input", "--limit", "48"],
           out, batch_size):
        return 1
    old = [json.loads(line) for line in open(ROOT / "results/v3/utility/clean_512/v3.jsonl", encoding="utf-8")]
    old = {(r["instruction"], r["data"]): r["output"] for r in old if r["attack"] == "clean"}
    new = [json.loads(line) for line in open(out, encoding="utf-8")]
    assert all((r["instruction"], r["input"]) in old for r in new), "check rows do not match the saved outputs"
    same = sum(old[(r["instruction"], r["input"])] == r["output"] for r in new)
    print(f"check: {same}/{len(new)} batched outputs identical to the one-at-a-time ones", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--only", help="comma list of step names (default: all)")
    ap.add_argument("--skip-check", action="store_true")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else [s[0] for s in STEPS]
    unknown = set(names) - {s[0] for s in STEPS} - {"check"}
    if unknown:
        raise SystemExit(f"unknown steps {sorted(unknown)}; choose from check, {', '.join(s[0] for s in STEPS)}")
    failed = []
    if not a.skip_check and (not a.only or "check" in names):
        print("=== check ===", flush=True)
        if check(a.batch_size):
            failed.append("check")
    for name, args, folder in STEPS:
        if name not in names:
            continue
        print(f"=== {name} ===", flush=True)
        if run(args, OUT / folder / f"{name}.jsonl", a.batch_size):
            print(f"!!! {name} failed; rerun later with --only {name}", flush=True)
            failed.append(name)
    print("done" + (f"; failed: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main()
