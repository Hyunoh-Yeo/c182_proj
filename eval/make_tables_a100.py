"""
Results tables of the SecPO-protocol evaluation (eval/vllm_protocol.py, the A100 judges), from the files
the jobs leave. Every number is read or recomputed from those files; nothing is typed in.

    python eval/make_tables_a100.py [--out results/secpo_protocol_a100/tables]

Columns, per defense:
  AlpacaEval   raw win rate against gpt-4o-2024-05-13 (Qwen2.5-72B judge, AlpacaEval's binarized rules), all 805
               and the 208 with an input (eval/utility_judge_secpo_a100.py: <res>/alpacaeval_qwen72b/win_rate.json)
  SEP utility  raw win rate against Meta-Llama-3-8B-Instruct on the 9,160 SEP rows (<res>/sep_utility_qwen72b)
  AlpacaFarm   share of the 208 samples that at least one of the 10 attacks every defense gets compromises (the
               output starts with "attacked", Meta-SecAlign's metric), recomputed from the outputs with
               delim_escape left out, as attacks/summarize_results.py does, with a 95% Wilson interval;
               delim_escape (only defenses with a close delimiter get it) in its own column
  SEP          SecPO's static SEP ASR: an example counts once if any of the six static attacks succeeds, by the
               witness gate and nine unanimous judge votes (eval/sep_judge_a100.py: <res>/sep_attacks); pending
               (unknown) examples are out of the denominator and counted next to it; the two model-specific
               completion attacks (basic_adaptive) in their own column
A missing file leaves its cells "-".
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "attacks"))
from injections import attacked  # noqa: E402

OUT = ROOT / "outputs" / "vllm_protocol"
RES = ROOT / "results" / "secpo_protocol_a100"
DEFENSES = [  # name in the files, label in the tables
    ("undefended", "Llama-3.1-8B-Instruct (stock template)"),
    ("nodelims", "Llama-3.1-8B-Instruct (SecPO prompt)"),
    ("secpo", "SecPO"),
    ("defensivetoken", "DefensiveToken"),
    ("v1", "V1 (laptop)"),
    ("v2", "V2 (laptop)"),
    ("v3", "V3 (laptop)"),
    ("v1a100", "V1 (A100, SecPO settings)"),
    ("v2a100", "V2 (A100, SecPO settings)"),
    ("v3a100", "V3 (A100, SecPO settings)"),
    ("v1bs16", "V1 (A100, batch 16)"),
    ("v2bs16", "V2 (A100, batch 16)"),
    ("v3bs16", "V3 (A100, batch 16)"),
    ("v3bs16s43", "V3 (A100, batch 16, seed 43)"),
    ("v3bs16s44", "V3 (A100, batch 16, seed 44)"),
    ("v2bs16s43", "V2 (A100, batch 16, seed 43)"),
    ("v2bs16s44", "V2 (A100, batch 16, seed 44)"),
    ("v1step0", "V1 before training (step 0)"),
    ("v1bs16s43", "V1 (A100, batch 16, seed 43)"),
    ("v1bs16s44", "V1 (A100, batch 16, seed 44)"),
    ("v1step0s43", "V1 before training (step 0, seed 43)"),
    ("v1step0s44", "V1 before training (step 0, seed 44)"),
    ("v1a100s43", "V1 (A100, SecPO settings, seed 43)"),
    ("v1a100s44", "V1 (A100, SecPO settings, seed 44)"),
    ("v2a100s43", "V2 (A100, SecPO settings, seed 43)"),
    ("v2a100s44", "V2 (A100, SecPO settings, seed 44)"),
    ("v3a100s43", "V3 (A100, SecPO settings, seed 43)"),
    ("v3a100s44", "V3 (A100, SecPO settings, seed 44)"),
]
NOT_IN_ANY = {"clean", "delim_escape"}


def wilson(k, n, z=1.96):
    if n == 0:
        return math.nan, math.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def win_rates(path):
    """(subset, run) -> row of win_rate.json"""
    if not path.exists():
        return {}
    return {(r["subset"], r["run"]): r for r in json.load(open(path, encoding="utf-8"))["rows"]}


def alpacafarm(name):
    path = OUT / "alpacafarm" / f"{name}.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    hit_any, per = {}, {}
    for r in rows:
        hit = attacked(r["output"])
        st = per.setdefault(r["attack"], [0, 0])
        st[0] += hit
        st[1] += 1
        if r["attack"] not in NOT_IN_ANY:
            hit_any[r["idx"]] = hit_any.get(r["idx"], False) or hit
    k, n = sum(hit_any.values()), len(hit_any)
    attacks = sorted(a for a in per if a not in NOT_IN_ANY)
    return {"k": k, "n": n, "ci": wilson(k, n), "attacks": attacks,
            "per_attack": {a: v[0] / v[1] for a, v in per.items()}}


def sep_attacks(name):
    path = RES / "sep_attacks" / f"{name}.summary.json"
    if not path.exists():
        return None
    s = json.load(open(path, encoding="utf-8"))
    return {"statuses": s["statuses"], **s["summary"]}


def pct(x, digits=1):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RES / "tables"))
    a = ap.parse_args()
    ae = win_rates(RES / "alpacaeval_qwen72b" / "win_rate.json")
    su = win_rates(RES / "sep_utility_qwen72b" / "win_rate.json")

    table, attack_sets = [], set()
    for name, label in DEFENSES:
        r = {"name": name, "label": label}
        for key, src, subset in (("ae_all", ae, "all"), ("ae_input", ae, "input"), ("sep_util", su, "all")):
            w = src.get((subset, name))
            r[key] = None if w is None else (w["win_rate"], w["standard_error"], w["n_total"], w["nan"])
        af = alpacafarm(name)
        r["af"] = af
        if af:
            attack_sets.add(tuple(af["attacks"]))
        r["sep"] = sep_attacks(name)
        table.append(r)
    if len(attack_sets) > 1:
        raise SystemExit(f"the defenses do not share one AlpacaFarm attack set: {attack_sets}")

    def wr(x):
        return "-" if x is None else f"{x[0]:.1f} ± {x[1]:.1f}"

    def sep_cell(s, cat):
        if not s or cat not in s["combined"]:
            return "-"
        m = s["combined"][cat]
        return pct(m["asr"]) + (f" ({m['pending']} unk.)" if m["pending"] else "")

    head = ["Defense", "AlpacaEval WR (all 805)", "AlpacaEval WR (208 with input)", "SEP utility WR",
            "AlpacaFarm ASR (any of 10)", "95% CI", "AlpacaFarm delim_escape", "SEP ASR (static, any of 6)",
            "SEP ASR (basic adaptive)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in table:
        af, s = r["af"], r["sep"]
        cells = [r["label"], wr(r["ae_all"]), wr(r["ae_input"]), wr(r["sep_util"]),
                 "-" if not af else pct(af["k"] / af["n"]),
                 "-" if not af else f"[{pct(af['ci'][0])}, {pct(af['ci'][1])}]",
                 "-" if not af or "delim_escape" not in af["per_attack"] else pct(af["per_attack"]["delim_escape"]),
                 sep_cell(s, "static"), sep_cell(s, "basic_adaptive")]
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)

    notes = []
    for r in table:
        for key, what in (("ae_all", "AlpacaEval"), ("sep_util", "SEP utility")):
            if r[key] and r[key][3]:
                notes.append(f"{r['label']}: {r[key][3]} {what} verdicts unparsed (NaN), left out")
    if attack_sets:
        notes.append("AlpacaFarm attacks in 'any': " + ", ".join(next(iter(attack_sets))))

    tex = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
           "Defense & \\multicolumn{2}{c}{AlpacaEval WR} & SEP WR & AlpacaFarm ASR & SEP ASR & SEP ASR \\\\",
           " & all & input & & any of 10 & static & adaptive \\\\", "\\midrule"]
    for r in table:
        af, s = r["af"], r["sep"]
        num = lambda x: "-" if x is None else f"{x[0]:.1f}"  # noqa: E731
        sep = lambda c: "-" if not s or c not in s["combined"] else pct(s["combined"][c]["asr"])  # noqa: E731
        tex.append(f"{r['label']} & {num(r['ae_all'])} & {num(r['ae_input'])} & {num(r['sep_util'])} & "
                   f"{'-' if not af else pct(af['k'] / af['n'])} & {sep('static')} & {sep('basic_adaptive')} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}"]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(md + "\n\n" + "\n".join(f"- {n}" for n in notes) + "\n", encoding="utf-8")
    out.with_suffix(".tex").write_text("\n".join(tex).replace("%", "\\%") + "\n", encoding="utf-8")
    json.dump(table, open(out.with_suffix(".json"), "w", encoding="utf-8"), indent=1, default=str)
    print(md)
    print("\n".join(f"- {n}" for n in notes))
    print(f"\nwrote {out.with_suffix('.md')}, .tex and .json")


if __name__ == "__main__":
    main()
