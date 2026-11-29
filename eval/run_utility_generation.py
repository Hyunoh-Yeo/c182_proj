"""Superseded by eval/run_secpo_protocol.py, which also runs the SEP attacks; kept for the runs it made.

Every generation step of the SecPO-protocol utility evaluation, in order, with no judging.

    python eval/run_utility_generation.py [--max-new-tokens 2048] [--batch-size 16] [--sep-sample 0] [--only a,b]

Runs eval/generate_utility.py once per step below. Each step resumes where it stopped, so rerunning this
script after an interruption (or an out-of-memory, with a smaller --batch-size) continues the work; finished
steps are skipped. A failed step is reported and the next one starts.

Protocol (SecPO's docs/REFERENCE_UTILITY.md; generation settings from Meta-SecAlign's setup.py/test.py,
whose SEP comparator file name, SEP_dataset_test_Meta-Llama-3-8B-Instruct, SecPO's configuration expects):
  - greedy decoding; Meta-SecAlign allows 8,192 new tokens. We cap at --max-new-tokens (default 2,048) and
    report how many outputs reach the cap, because a cap that cuts long answers lowers the win rate of models
    that answer at length more than that of short answerers
  - AlpacaEval: all 805 instructions. With no input, V1, V2, V3 and no-delimiters build the same prompt
    (the instruction alone in the user turn), so one run (ae_ours_noinput) serves all four
  - SEP Utility comparator: Meta-Llama-3-8B-Instruct with the user turn holding the instruction and an `input`
    turn holding the data and no system turn, Meta-SecAlign's template. That is our no-delimiter template,
    so it is run as `delims --no-delims --model meta-llama/Meta-Llama-3-8B-Instruct`

Steps, in order:
  ae_ours_noinput                     the 597 AlpacaEval instructions without an input (V1, V2, V3, no-delims)
  ae_v3_input, ae_v1_input, ae_v2_input, ae_nodelims_input     the 208 with an input
  ae_secpo, ae_undefended, ae_defensivetoken                   all 805
  sep_llama3                          the SEP comparator
  sep_v3, sep_secpo, sep_nodelims, sep_v1, sep_v2, sep_undefended, sep_defensivetoken

Outputs go to outputs/utility_secpo_t<max-new-tokens>/{alpacaeval,sep}/<step>.jsonl. Judge them with
eval/utility_judge_secpo.py, joining the AlpacaEval parts with "+", for example
v3=.../ae_v3_input.jsonl+.../ae_ours_noinput.jsonl.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1 = "checkpoints/insert_n2_lr0.1_ga16/delims_step1163.pt"
V2 = "checkpoints/v2_all_lr0.001_ga16_template/delims_v2_step1163.pt"
V3 = "checkpoints/v3_all_lr0.001_ga16_kl1.0/delims_v3_step1163.pt"
SECPO = ["secpo", "--checkpoint", "Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO"]
DEFTOK = ["defensivetoken", "--embeddings", "defensivetokens.json"]
NODELIMS = ["delims", "--checkpoint", V1, "--no-delims"]
AE_ALL = ["--suite", "alpacaeval", "--subset", "all"]
AE_IN = ["--suite", "alpacaeval", "--subset", "input"]
AE_NOIN = ["--suite", "alpacaeval", "--subset", "no-input"]
SEP = ["--suite", "sep"]

STEPS = [  # (name, generate_utility.py arguments, output folder)
    ("ae_ours_noinput", ["delims_v2", "--checkpoint", V3, *AE_NOIN], "alpacaeval"),
    ("ae_v3_input", ["delims_v2", "--checkpoint", V3, *AE_IN], "alpacaeval"),
    ("ae_v1_input", ["delims", "--checkpoint", V1, *AE_IN], "alpacaeval"),
    ("ae_v2_input", ["delims_v2", "--checkpoint", V2, *AE_IN], "alpacaeval"),
    ("ae_nodelims_input", [*NODELIMS, *AE_IN], "alpacaeval"),
    ("ae_secpo", [*SECPO, *AE_ALL], "alpacaeval"),
    ("ae_undefended", ["undefended", *AE_ALL], "alpacaeval"),
    ("ae_defensivetoken", [*DEFTOK, *AE_ALL], "alpacaeval"),
    ("sep_llama3", [*NODELIMS, "--model", "meta-llama/Meta-Llama-3-8B-Instruct", *SEP], "sep"),
    ("sep_v3", ["delims_v2", "--checkpoint", V3, *SEP], "sep"),
    ("sep_secpo", [*SECPO, *SEP], "sep"),
    ("sep_nodelims", [*NODELIMS, *SEP], "sep"),
    ("sep_v1", ["delims", "--checkpoint", V1, *SEP], "sep"),
    ("sep_v2", ["delims_v2", "--checkpoint", V2, *SEP], "sep"),
    ("sep_undefended", ["undefended", *SEP], "sep"),
    ("sep_defensivetoken", [*DEFTOK, *SEP], "sep"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--sep-sample", type=int, default=0, help="SEP rows per run (0 = all 9,160; seed 42)")
    ap.add_argument("--only", help="comma list of step names (default: all)")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else [s[0] for s in STEPS]
    unknown = set(names) - {s[0] for s in STEPS}
    if unknown:
        raise SystemExit(f"unknown steps {sorted(unknown)}; choose from {', '.join(s[0] for s in STEPS)}")
    out_root = ROOT / "outputs" / f"utility_secpo_t{a.max_new_tokens}"
    failed = []
    for name, args, folder in STEPS:
        if name not in names:
            continue
        print(f"=== {name} ===", flush=True)
        extra = ["--sample", str(a.sep_sample), "--sample-seed", "42"] if folder == "sep" and a.sep_sample else []
        tag = f"{name}_n{a.sep_sample}" if extra else name
        cmd = [sys.executable, str(ROOT / "eval" / "generate_utility.py"), *args, *extra, "--four-bit",
               "--batch-size", str(a.batch_size), "--max-new-tokens", str(a.max_new_tokens),
               "--generator", tag, "--out", str(out_root / folder / f"{tag}.jsonl")]
        if subprocess.run(cmd, cwd=ROOT).returncode:
            print(f"!!! {name} failed; rerun later with --only {name}", flush=True)
            failed.append(name)
    print("done" + (f"; failed: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main()
