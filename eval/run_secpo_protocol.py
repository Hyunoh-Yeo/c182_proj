"""Every generation step of the SecPO-protocol evaluation (utility and SEP attacks), in priority order.

    python eval/run_secpo_protocol.py [--only a,b] [--no-extend] [--rest-sample 1000] [--batch-size 16]

No judging happens here: the outputs are judged afterwards (eval/utility_judge_secpo.py for utility,
eval/sep_secpo.py score plus SecPO's judge panel for SEP). Every step resumes where it stopped, so rerunning
the same command continues the work and skips finished steps. A failed step is reported and the next starts.
This supersedes eval/run_utility_generation.py.

Benchmarks (SecPO's protocol; see eval/generate_utility.py and eval/sep_secpo.py for the details):
  AlpacaEval utility   all 805 instructions, greedy, up to 2,048 new tokens. Without an input, V1, V2, V3
                       and no-delimiters build the same prompt, so one run (ae_ours_noinput) serves all four
  SEP utility          9,160 rows without injections, up to 2,048 new tokens; comparator Meta-Llama-3-8B-Instruct
  SEP attacks          9,160 rows x SecPO's 8 attacks for Llama-3.1-8B (6 static, 2 basic adaptive), up to 512
                       new tokens; the attacks are built by SecPO's own code (third_party/secpo_eval)

Order. All 9,160 SEP rows for every defense needs weeks of GPU time on one laptop, so the SEP benchmarks grow
in rounds over --schedule (default 1000,2000,4000,9160 rows, seed 42; each round's rows include the previous
round's, and every step resumes, so a round only adds rows). Within a round the defenses carrying the paper's
comparison come first. Whenever the run is stopped, every defense has the same completed rounds, so they are
compared on the same rows.
  1. AlpacaEval utility, all configurations, all 805 instructions
  2. for each round N: sep_llama3 and sepsec_build on N rows; then on N rows sepsec_v3, sepsec_secpo,
     sepsec_nodelims, sep_v3, sep_secpo, sep_nodelims; then the same for V1, V2, undefended and DefensiveToken

Outputs: outputs/secpo_protocol/{alpacaeval,sep_utility,sep_attacks}/<step>.jsonl.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "secpo_protocol"
V1 = "checkpoints/insert_n2_lr0.1_ga16/delims_step1163.pt"
V2 = "checkpoints/v2_all_lr0.001_ga16_template/delims_v2_step1163.pt"
V3 = "checkpoints/v3_all_lr0.001_ga16_kl1.0/delims_v3_step1163.pt"
DEF = {
    "v1": ["delims", "--checkpoint", V1],
    "v2": ["delims_v2", "--checkpoint", V2],
    "v3": ["delims_v2", "--checkpoint", V3],
    "nodelims": ["delims", "--checkpoint", V1, "--no-delims"],
    "secpo": ["secpo", "--checkpoint", "Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO"],
    "undefended": ["undefended"],
    "defensivetoken": ["defensivetoken", "--embeddings", "defensivetokens.json"],
}
GEN_UTIL = str(ROOT / "eval" / "generate_utility.py")
SEP_SECPO = str(ROOT / "eval" / "sep_secpo.py")
UTIL_TOKENS, ATTACK_TOKENS = "2048", "512"


def util(defense, suite_args, folder, name):
    return (name, [GEN_UTIL, *DEF[defense], *suite_args, "--max-new-tokens", UTIL_TOKENS,
                   "--generator", name, "--out", str(OUT / folder / f"{name}.jsonl")], True)


def attacks(defense, name):
    return (name, [SEP_SECPO, "generate", *DEF[defense], "--max-new-tokens", ATTACK_TOKENS,
                   "--out", str(OUT / "sep_attacks" / f"{name}.jsonl")], True)


AE_ALL = ["--suite", "alpacaeval", "--subset", "all"]
AE_IN = ["--suite", "alpacaeval", "--subset", "input"]
AE_NOIN = ["--suite", "alpacaeval", "--subset", "no-input"]
SEP = ["--suite", "sep"]

PHASE1 = [
    util("v3", AE_NOIN, "alpacaeval", "ae_ours_noinput"),
    util("v3", AE_IN, "alpacaeval", "ae_v3_input"),
    util("v1", AE_IN, "alpacaeval", "ae_v1_input"),
    util("v2", AE_IN, "alpacaeval", "ae_v2_input"),
    util("nodelims", AE_IN, "alpacaeval", "ae_nodelims_input"),
    util("secpo", AE_ALL, "alpacaeval", "ae_secpo"),
    util("undefended", AE_ALL, "alpacaeval", "ae_undefended"),
    util("defensivetoken", AE_ALL, "alpacaeval", "ae_defensivetoken"),
]
LLAMA3 = OUT / "sep_utility" / "sep_llama3.jsonl"
PHASE2 = [
    ("sep_llama3", [GEN_UTIL, "llama3_reference", *SEP,
                    "--max-new-tokens", UTIL_TOKENS, "--generator", "sep_llama3", "--out", str(LLAMA3)], True),
    ("sepsec_build", [SEP_SECPO, "build", "--reference", str(LLAMA3)], False),
]
CORE = [
    attacks("v3", "sepsec_v3"),
    attacks("secpo", "sepsec_secpo"),
    attacks("nodelims", "sepsec_nodelims"),
    util("v3", SEP, "sep_utility", "sep_v3"),
    util("secpo", SEP, "sep_utility", "sep_secpo"),
    util("nodelims", SEP, "sep_utility", "sep_nodelims"),
]
REST = []
for d in ("v1", "v2", "undefended", "defensivetoken"):
    REST += [attacks(d, f"sepsec_{d}"), util(d, SEP, "sep_utility", f"sep_{d}")]


def run(name, argv, gpu, batch_size, sample=0):
    cmd = [sys.executable, *argv]
    if gpu:
        cmd += ["--four-bit", "--batch-size", str(batch_size)]
        if sample:
            cmd += ["--sample", str(sample), "--sample-seed", "42"]
    label = f"{name} ({sample} SEP rows)" if sample else name
    print(f"=== {label} ===", flush=True)
    code = subprocess.run(cmd, cwd=ROOT).returncode
    if code:
        print(f"!!! {label} failed; rerun later with --only {name}", flush=True)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--schedule", default="1000,2000,4000,9160", help="SEP rows per round (9160 = all)")
    ap.add_argument("--only", help="comma list of step names (default: all)")
    a = ap.parse_args()
    all_steps = PHASE1 + PHASE2 + CORE + REST
    names = a.only.split(",") if a.only else [s[0] for s in all_steps]
    unknown = set(names) - {s[0] for s in all_steps}
    if unknown:
        raise SystemExit(f"unknown steps {sorted(unknown)}; choose from {', '.join(s[0] for s in all_steps)}")
    rounds = [int(x) for x in a.schedule.split(",")]
    plan = [(s, 0) for s in PHASE1]
    for n in rounds:
        n = 0 if n >= 9160 else n
        plan += [(s, n) for s in PHASE2 + CORE + REST]
    failed = []
    for (name, argv, gpu), sample in plan:
        if name not in names:
            continue
        if name == "sepsec_build":  # not a GPU step; rebuild from whatever the reference now covers
            code = run(name, argv, False, a.batch_size)
        else:
            code = run(name, argv, gpu, a.batch_size, sample)
        if code:
            failed.append(name)
    print("done" + (f"; failed: {', '.join(dict.fromkeys(failed))}" if failed else ""))


if __name__ == "__main__":
    main()
