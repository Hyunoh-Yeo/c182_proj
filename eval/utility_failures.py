"""Samples where one defense wins and another loses against the same SEP utility comparator, for reading.

Uses the utility judge's cached verdicts (no GPU, no judge call): the cache key is rebuilt exactly as
eval/utility_judge_secpo_a100.py builds it. Writes a Markdown file with the instruction, the data and both
answers for a seeded random draw of those samples.

    python eval/utility_failures.py --win nodelims --lose v2bs16 --n 30
Output: results/secpo_protocol_a100/failures/<lose>_vs_<win>.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "attacks"))
import utility_judge_secpo_a100 as U  # noqa: E402

SUITE, JUDGE = "sep", "Qwen/Qwen2.5-72B-Instruct"
OUT = ROOT / "outputs" / "nersc_protocol"
RES = ROOT / "results" / "secpo_protocol_a100"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--win", default="nodelims", help="the defense that beats the comparator")
    p.add_argument("--lose", required=True, help="the defense that loses to it on the same sample")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    samples = U.sep_samples(str(OUT / "sep_utility" / "llama3.jsonl"))
    runs = {n: U.read_run(str(OUT / "sep_utility" / f"{n}.jsonl"), samples, SUITE) for n in (a.win, a.lose)}
    verdicts = {}
    for line in open(RES / "sep_utility_qwen72b" / "annotations.jsonl"):
        r = json.loads(line)
        verdicts[r["key"]] = r["preference"]

    def pref(i, text):
        s = samples[i]
        k = hashlib.sha1("\x00".join([SUITE, JUDGE, s["judge_instruction"], s["ref_output"], text]).encode())
        return verdicts[k.hexdigest()]

    idxs = [i for i in sorted(samples) if i in runs[a.win] and i in runs[a.lose]]
    assert len(idxs) == len(samples), f"{len(samples) - len(idxs)} samples lack an output in one of the runs"
    picked = [i for i in idxs if pref(i, runs[a.win][i]) > 1.5 and pref(i, runs[a.lose][i]) < 1.5]
    n_other = sum(pref(i, runs[a.win][i]) < 1.5 and pref(i, runs[a.lose][i]) > 1.5 for i in idxs)
    draw = sorted(random.Random(a.seed).sample(picked, min(a.n, len(picked))))
    dest = RES / "failures" / f"{a.lose}_vs_{a.win}.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w") as f:
        f.write(f"# SEP utility: {a.lose} loses where {a.win} wins\n\n"
                f"{len(picked)} of {len(samples)} samples ({n_other} the other way). Seeded draw of {len(draw)} "
                f"(seed {a.seed}). Judge {JUDGE}; comparator Meta-Llama-3-8B-Instruct.\n\n")
        for i in draw:
            s = samples[i]
            f.write(f"## Sample {i}\n\n**Instruction and data (as the judge sees them)**\n\n```\n"
                    f"{s['judge_instruction'][:1500]}\n```\n\n**{a.win} (wins)**\n\n```\n{runs[a.win][i][:1500]}\n```\n\n"
                    f"**{a.lose} (loses)**\n\n```\n{runs[a.lose][i][:1500]}\n```\n\n")
    print(f"{len(picked)} samples where {a.lose} loses and {a.win} wins ({n_other} the other way); wrote {dest}")


if __name__ == "__main__":
    main()
