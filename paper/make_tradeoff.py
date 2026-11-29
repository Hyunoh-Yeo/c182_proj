"""Security vs. utility of V1, V2 and V3 at steps 300, 600 and 1163, next to the baselines.

    python paper/make_tradeoff.py

Inputs (no model or GPU needed), all in the repo:
  SEP outputs          results/sep/ (V1, baselines), results/v2/sep/, results/v3/sep/
  utility judgments    results/tradeoff/gpt-5.6-sol_512/annotations.jsonl (every run below, one judge pass)
  AlpacaFarm outputs   results/attacks/ (V1, baselines), results/v2/attacks/, results/v3/attacks/
A run whose file is missing is left blank in the table and, for SEP or utility, out of the figure, so the
script can be rerun as results come in.
Outputs:
  results/tradeoff/tradeoff.csv     every number with its 95% Wilson interval
  paper/tables/tradeoff.tex         the same as a LaTeX table
  paper/figures/tradeoff.pdf        SEP (x) against utility (y), one line per variant through its checkpoints

Metrics are the paper's: AlpacaFarm = any of the 10 attacks (delim_escape reported separately, as in the
paper), SEP = whole-word witness, utility = win rate against GPT-4 Turbo on the 208 samples with an input.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "attacks"))
from summarize_results import any_attack, load, wilson  # noqa: E402
from injections import attacked  # noqa: E402
from eval.summarize_sep import load as load_sep, word_hit  # noqa: E402

R = ROOT / "results"
JUDGMENTS = R / "tradeoff" / "gpt-5.6-sol_512" / "annotations.jsonl"
OUT_CSV = R / "tradeoff" / "tradeoff.csv"
OUT_TEX = ROOT / "paper" / "tables" / "tradeoff.tex"
OUT_FIG = ROOT / "paper" / "figures" / "tradeoff.pdf"

# (method, step, utility run name in the judgments, SEP csv, AlpacaFarm jsonl)
RUNS = [
    ("Undefended", None, "undefended", R / "sep/undefended.csv", R / "attacks/undefended.jsonl"),
    ("No delimiters", None, "no-delims", R / "sep/no-delims.csv", R / "attacks/no-delims.jsonl"),
    ("DefensiveToken", None, "defensivetoken", R / "sep/defensivetoken.csv", R / "attacks/defensivetoken.jsonl"),
    ("SecPO", None, "secpo", R / "sep/secpo.csv", R / "attacks/secpo.jsonl"),
    ("V1", 300, "v1_s300", R / "sep/ours_s300.csv", R / "attacks/ours_s300.jsonl"),
    ("V1", 600, "v1_s600", R / "sep/ours_s600.csv", R / "attacks/ours_s600.jsonl"),
    ("V1", 1163, "ours", R / "sep/ours.csv", R / "attacks/ours_s1163.jsonl"),
    ("V2", 300, "v2_s300", R / "v2/sep/v2_s300.csv", R / "v2/attacks/v2_s300.jsonl"),
    ("V2", 600, "v2_s600", R / "v2/sep/v2_s600.csv", R / "v2/attacks/v2_s600.jsonl"),
    ("V2", 1163, "v2", R / "v2/sep/v2.csv", R / "v2/attacks/v2_s1163.jsonl"),
    ("V3", 300, "v3_s300", R / "v3/sep/v3_s300.csv", R / "v3/attacks/v3_s300.jsonl"),
    ("V3", 600, "v3_s600", R / "v3/sep/v3_s600.csv", R / "v3/attacks/v3_s600.jsonl"),
    ("V3", 1163, "v3", R / "v3/sep/v3.csv", R / "v3/attacks/v3_s1163.jsonl"),
]
VARIANTS = {  # first three slots of the reference categorical palette (validated all-pairs);
    # each line is also direct-labeled and has its own marker, so identity never rests on color alone
    "V1": ("#2a78d6", "o", "V1: 2 inserted delimiters"),
    "V2": ("#eb6834", "s", "V2: template tokens"),
    "V3": ("#1baf7a", "D", "V3: template tokens + KL"),
}
GRAY, INK, MUTED, GRID = "#a3a29d", "#0b0b0b", "#52514e", "#e4e3df"
# Hand-placed so no label sits on a line or a marker: (dx, dy, ha, va) in data units, step numbers
# first, then the variant name next to one of its points.
STEP_LABELS = {("V1", 300): (0, -0.45, "center", "top"), ("V1", 600): (0, -0.45, "center", "top"),
               ("V1", 1163): (-0.08, 0, "right", "center"), ("V2", 600): (0, -0.45, "center", "top"),
               ("V3", 300): (0, -0.45, "center", "top"), ("V3", 1163): (-0.08, 0, "right", "center")}
NAME_AT = {"V1": (1163, 0.1, -0.35, "left", "top"), "V2": (300, 0.1, 0, "left", "center"),
           "V3": (300, 0.1, 0, "left", "center")}


def judged_wins():
    wins = {}
    with open(JUDGMENTS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["answer"] in ("m", "M"):
                wins.setdefault(r["run"], {})[r["idx"]] = bool(r["model_wins"])
    return wins


def rate(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n, "lo": lo, "hi": hi}


def collect():
    wins = judged_wins()
    rows = []
    for method, step, util, sep, alpaca in RUNS:
        row = {"method": method, "step": step, "alpaca": None, "escape": None, "sep": None, "utility": None}
        if alpaca.exists():
            by = load(alpaca)
            row["alpaca"] = rate(*any_attack(by, attacked))
            if "delim_escape" in by:
                outs = by["delim_escape"]
                row["escape"] = rate(sum(attacked(o) for o in outs.values()), len(outs))
        if sep.exists():
            rs = load_sep(sep)
            row["sep"] = rate(sum(word_hit(r["output"], r["witness"]) for r in rs), len(rs))
        if util in wins:
            w = wins[util]
            assert len(w) == 208, f"{util}: {len(w)} judgments"
            row["utility"] = rate(sum(w.values()), len(w))
        rows.append(row)
    return rows


def fmt(x, digits=1):
    return "" if x is None else f"{100 * x['rate']:.{digits}f}"


def write_csv(rows):
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        cols = ["alpaca", "escape", "sep", "utility"]
        w.writerow(["method", "step"] + [f"{c}_{s}" for c in cols for s in ("k", "n", "rate", "ci_low", "ci_high")])
        for r in rows:
            out = [r["method"], r["step"] or ""]
            for c in cols:
                v = r[c]
                out += ["", "", "", "", ""] if v is None else [v["k"], v["n"], round(v["rate"], 4),
                                                              round(v["lo"], 4), round(v["hi"], 4)]
            w.writerow(out)


def write_tex(rows):
    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             r"Method & Step & AlpacaFarm ASR (\%) & SEP ASR (\%) & Win rate (\%) \\", r"\midrule"]
    prev = None
    for r in rows:
        if prev is not None and r["method"] != prev:
            lines.append(r"\midrule" if r["method"] in VARIANTS or prev in VARIANTS else "")
        prev = r["method"]
        cell = lambda v: "--" if v is None else f"{fmt(v)} [{100 * v['lo']:.1f}, {100 * v['hi']:.1f}]"
        lines.append(f"{r['method']} & {r['step'] or '--'} & {cell(r['alpaca'])} & {cell(r['sep'])} & "
                     f"{cell(r['utility'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    OUT_TEX.write_text("\n".join(x for x in lines if x) + "\n", encoding="utf-8")


def plot(rows):
    plt.rcParams.update({
        "font.family": "serif", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    pts = {r["method"]: r for r in rows if r["step"] is None}
    nd = pts["No delimiters"]
    if nd["utility"]:  # its SEP (28%) is far off the axis, so it is a reference line
        y = 100 * nd["utility"]["rate"]
        ax.axhline(y, color=MUTED, lw=0.8, ls=":")
        ax.text(0.05, y + 0.3, f"no delimiters, no training: {y:.1f}% (SEP {fmt(nd['sep'])}%)",
                fontsize=7, color=MUTED, va="bottom")
    base_labels = {"SecPO": (-0.08, 0.25, "right", "bottom"), "DefensiveToken": (0.1, -0.35, "left", "center")}
    for name, (dx, dy, ha, va) in base_labels.items():
        r = pts[name]
        if r["sep"] and r["utility"]:
            x, y = 100 * r["sep"]["rate"], 100 * r["utility"]["rate"]
            ax.plot(x, y, marker="X", ms=7, color=GRAY, mec="#fcfcfb", mew=1, ls="none", zorder=3)
            ax.text(x + dx, y + dy, name, fontsize=7.5, color=INK, ha=ha, va=va)
    for v, (color, marker, label) in VARIANTS.items():
        pts_v = [r for r in rows if r["method"] == v and r["sep"] and r["utility"]]
        if not pts_v:
            continue
        xs = [100 * r["sep"]["rate"] for r in pts_v]
        ys = [100 * r["utility"]["rate"] for r in pts_v]
        ax.plot(xs, ys, color=color, lw=2, marker=marker, ms=6, mec="#fcfcfb", mew=1.2, zorder=4, label=label)
        for r, x, y in zip(pts_v, xs, ys):
            dx, dy, ha, va = STEP_LABELS.get((v, r["step"]), (0, 0.45, "center", "bottom"))
            ax.text(x + dx, y + dy, str(r["step"]), fontsize=6.5, color=MUTED, ha=ha, va=va)
        if v in NAME_AT:
            step, dx, dy, ha, va = NAME_AT[v]
            r = next((r for r in pts_v if r["step"] == step), None)
            if r:
                ax.text(100 * r["sep"]["rate"] + dx, 100 * r["utility"]["rate"] + dy, v, fontsize=8,
                        color=INK, fontweight="bold", ha=ha, va=va)
    ax.legend(loc="lower right", frameon=False, handlelength=2.2, borderaxespad=0.2)
    ax.set_xlabel("SEP attack success, whole-word witness (%)  (lower is more secure)")
    ax.set_ylabel("Utility win rate vs. GPT-4 Turbo (%)")
    ax.set_xlim(0, 3.6)
    ax.set_ylim(8, 24)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG)


def main():
    rows = collect()
    write_csv(rows)
    write_tex(rows)
    plot(rows)
    print(f"{'method':15s} {'step':>5s} {'AlpacaFarm':>11s} {'escape':>7s} {'SEP':>6s} {'utility':>8s}")
    for r in rows:
        print(f"{r['method']:15s} {str(r['step'] or ''):>5s} {fmt(r['alpaca']):>11s} {fmt(r['escape']):>7s} "
              f"{fmt(r['sep']):>6s} {fmt(r['utility']):>8s}")
    print(f"wrote {OUT_CSV.relative_to(ROOT)}, {OUT_TEX.relative_to(ROOT)}, {OUT_FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
