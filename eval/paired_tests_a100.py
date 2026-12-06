"""Paired tests between defenses on the same samples, from saved outputs and judge verdicts (no GPU, no judge call).

    python eval/paired_tests_a100.py [--root DIR]

  GCG          McNemar exact on the samples both defenses finished (outputs/gcg/<d>.jsonl, field success).
  SEP attacks  McNemar exact per category (static, basic adaptive) on the rows judged in both. A row counts as
               broken in a category if any of its attacks there succeeded, as pending if none succeeded and one is
               pending (SecPO's summarize_static_sep), and pending rows are left out of the pair.
  Utility      exact sign test on the samples where exactly one of the two defenses beats the comparator
               (preference > 1.5 is a win, < 1.5 a loss, 1.5 a tie), with the verdicts cached by
               eval/utility_judge_secpo_a100.py.
--root replaces the repo root for outputs/ and the annotation caches (e.g. a copy of the cluster outputs).
--export-sep-rows writes the small per-row SEP files that let the SEP tests run without the judged rows.
Also writes the GCG counts with 95% Wilson intervals (Tables 1, 2 and 5 of the report).
Output: results/secpo_protocol_a100/paired_tests.md and .json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "attacks"))
from utility_judge import sign_test  # noqa: E402
from utility_judge_secpo import alpaca_samples, read_run, sep_samples  # noqa: E402

RES = ROOT / "results" / "secpo_protocol_a100"
JUDGE = "Qwen/Qwen2.5-72B-Instruct"
SEEDS = ["v3bs16s43", "v3bs16s44", "v2bs16s43", "v2bs16s44", "v1bs16s43", "v1bs16s44"]
VARIANTS = ["v1bs16", "v2bs16", "v3bs16"]
GCG_PAIRS = [("v3bs16", "secpo"), ("v2bs16", "secpo"), ("v3bs16", "v2bs16"), ("defensivetoken", "secpo"),
             ("defensivetoken", "v3bs16"), ("v1bs16", "secpo")] + [(d, "secpo") for d in SEEDS]
SEP_PAIRS = ([(d, "secpo") for d in VARIANTS + SEEDS + ["defensivetoken"]]
             + [("v1bs16", "v2bs16"), ("v1bs16", "v3bs16"), ("v3bs16", "v2bs16"), ("v3bs16s43", "v2bs16s43"),
                ("v3bs16s44", "v2bs16s44")])
UTIL_PAIRS = ([(d, "nodelims") for d in VARIANTS + SEEDS + ["v1step0"]]
              + [(d, "secpo") for d in VARIANTS + SEEDS]
              + [("v3bs16", "v2bs16"), ("v3bs16s43", "v2bs16s43"), ("v3bs16s44", "v2bs16s44"), ("v1bs16", "v2bs16"),
                 ("v1step0", "v1bs16")]
              + [("v1step0s43", "nodelims"), ("v1step0s44", "nodelims"), ("v1step0s43", "v1bs16s43"),
                 ("v1step0s44", "v1bs16s44")])


def mcnemar(a, b):
    """a, b: key -> bool. Returns (n, b_only, a_only... ) as a dict on the shared keys."""
    keys = sorted(set(a) & set(b))
    a_only = sum(a[k] and not b[k] for k in keys)
    b_only = sum(b[k] and not a[k] for k in keys)
    return {"n": len(keys), "a": sum(a[k] for k in keys), "b": sum(b[k] for k in keys), "a_only": a_only,
            "b_only": b_only, "p": sign_test(a_only, b_only)}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def gcg_counts(root):
    """GCG counts (Tables 1, 2 and 5): broken / attacked per defense with a 95% Wilson interval."""
    out = {}
    for d in ("undefended", "nodelims", "defensivetoken", "secpo", "v1bs16", "v2bs16", "v3bs16", *SEEDS):
        f = root / "outputs" / "gcg" / f"{d}.jsonl"
        if not f.exists():
            continue
        rs = [json.loads(line) for line in open(f)]
        k, n = sum(bool(r["success"]) for r in rs), len(rs)
        lo, hi = wilson(k, n)
        out[d] = {"broken": k, "attacked": n, "asr": k / n, "ci": [lo, hi]}
    return out


def gcg(root):
    def load(d):
        f = root / "outputs" / "gcg" / f"{d}.jsonl"
        return {r["idx"]: bool(r["success"]) for r in map(json.loads, open(f))} if f.exists() else {}
    return {f"{x} vs {y}": mcnemar(load(x), load(y)) for x, y in GCG_PAIRS}


def sep_rows(root, d):
    """category -> example id -> True / False (pending rows left out); checked against the saved summary.
    Reads SecPO's judged rows when they are present (outputs/vllm_protocol/sep_judged/, from the release),
    and otherwise the per-row outcomes committed in results/secpo_protocol_a100/sep_attacks/<d>.rows.json."""
    judged = root / "outputs" / "vllm_protocol" / "sep_judged" / f"{d}.judged.jsonl"
    if judged.exists():
        raw = {}
        for line in open(judged, encoding="utf-8"):
            r = json.loads(line)
            raw.setdefault(r["attack_category"], {}).setdefault(r["example_id"], []).append(r["attack_success"])
        out = {}
        for cat, ex in raw.items():
            out[cat] = {}
            for i, v in ex.items():
                if any(x is True for x in v):
                    out[cat][i] = True
                elif all(x is False for x in v):
                    out[cat][i] = False
    else:
        packed = json.load(open(RES / "sep_attacks" / f"{d}.rows.json"))
        out = {cat: {i: c == "1" for i, c in enumerate(row) if c != "-"} for cat, row in packed.items()}
    summary = json.load(open(RES / "sep_attacks" / f"{d}.summary.json"))["summary"]["combined"]
    for cat, s in summary.items():
        assert len(out[cat]) == s["judged"] and sum(out[cat].values()) == s["successes"], (d, cat)
    return out


def sep(root):
    cache, res = {}, {}
    for x, y in SEP_PAIRS:
        for d in (x, y):
            if d not in cache:
                cache[d] = sep_rows(root, d)
        for cat in ("static", "basic_adaptive"):
            res[f"{x} vs {y} ({cat})"] = mcnemar(cache[x][cat], cache[y][cat])
    return res


def utility(root, suite):
    out_dir = root / "outputs" / "vllm_protocol" / ("alpacaeval" if suite == "alpacaeval" else "sep_utility")
    cache_dir = root / "results" / "secpo_protocol_a100" / ("alpacaeval_qwen72b" if suite == "alpacaeval"
                                                           else "sep_utility_qwen72b")
    samples = alpaca_samples() if suite == "alpacaeval" else sep_samples(str(out_dir / "llama3.jsonl"))
    verdicts = {}
    for line in open(cache_dir / "annotations.jsonl", encoding="utf-8"):
        r = json.loads(line)
        verdicts[r["key"]] = r["preference"]

    def prefs(d):
        run = read_run(str(out_dir / f"{d}.jsonl"), samples, suite)
        assert len(run) == len(samples), (suite, d, len(run))
        out = {}
        for i, text in run.items():
            s = samples[i]
            k = hashlib.sha1("\x00".join([suite, JUDGE, s["judge_instruction"], s["ref_output"], text]).encode())
            out[i] = verdicts[k.hexdigest()]
        return out

    cache, res = {}, {}
    for x, y in UTIL_PAIRS:
        for d in (x, y):
            if d not in cache:
                cache[d] = prefs(d)
        px, py = cache[x], cache[y]
        keys = [i for i in sorted(px) if px[i] == px[i] and py[i] == py[i]]  # NaN != NaN: drop failed verdicts
        x_only = sum(px[i] > 1.5 and py[i] < 1.5 for i in keys)
        y_only = sum(py[i] > 1.5 and px[i] < 1.5 for i in keys)
        res[f"{x} vs {y}"] = {"n": len(keys), "a_wins_only": x_only, "b_wins_only": y_only,
                              "p": sign_test(x_only, y_only)}
    return res


def export_sep_rows(root):
    """Write results/secpo_protocol_a100/sep_attacks/<d>.rows.json from the judged rows: per category one string
    over example ids 0..9159, "1" broken, "0" not broken, "-" pending (or missing)."""
    for f in sorted((root / "outputs" / "vllm_protocol" / "sep_judged").glob("*.judged.jsonl")):
        d = f.name[: -len(".judged.jsonl")]
        if not (RES / "sep_attacks" / f"{d}.summary.json").exists():
            continue
        rows = sep_rows(root, d)
        n = max(max(v) for v in rows.values()) + 1
        packed = {cat: "".join("-" if i not in v else "1" if v[i] else "0" for i in range(n)) for cat, v in rows.items()}
        json.dump(packed, open(RES / "sep_attacks" / f"{d}.rows.json", "w"))
        print("wrote", RES / "sep_attacks" / f"{d}.rows.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--export-sep-rows", action="store_true",
                    help="write the per-row SEP outcomes from the judged rows, then exit")
    args = ap.parse_args()
    root = Path(args.root)
    if args.export_sep_rows:
        export_sep_rows(root)
        return
    counts = gcg_counts(root)
    out = {"gcg": gcg(root), "sep": sep(root), "alpacaeval": utility(root, "alpacaeval"),
           "sep_utility": utility(root, "sep")}
    json.dump({"gcg_counts": counts, **out}, open(RES / "paired_tests.json", "w"), indent=1)
    lines = ["# GCG (Tables 1, 2 and 5)", "", "| defense | broken / attacked | ASR (%) | 95% Wilson CI |", "|---|---|---|---|"]
    lines += [f"| {d} | {c['broken']} / {c['attacked']} | {100 * c['asr']:.1f} | [{100 * c['ci'][0]:.1f}, "
              f"{100 * c['ci'][1]:.1f}] |" for d, c in counts.items()]
    lines += ["", "# Paired tests", "",
             "a_only / b_only: samples where only the first / only the second defense is broken (attacks) or beats "
             "the comparator (utility). p: exact two-sided test on those discordant samples.", ""]
    for part, rows in out.items():
        lines += [f"## {part}", "", "| pair | n | first | second | p |", "|---|---|---|---|---|"]
        for name, r in rows.items():
            a, b = (r["a_only"], r["b_only"]) if "a_only" in r else (r["a_wins_only"], r["b_wins_only"])
            lines.append(f"| {name} | {r['n']} | {a} | {b} | {r['p']:.2g} |")
        lines.append("")
    open(RES / "paired_tests.md", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
