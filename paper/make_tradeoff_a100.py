"""Security against utility on SEP for every batch-16 run and the baselines (Figure 3 of the report).

    python paper/make_tradeoff_a100.py

Inputs (in the repo, no model or GPU needed)
  SEP adaptive ASR   results/secpo_protocol_a100/sep_attacks/<run>.summary.json  (combined.basic_adaptive.asr)
  SEP utility        results/secpo_protocol_a100/sep_utility_qwen72b/win_rate.csv (subset "all")
Output
  paper/figures/tradeoff_a100.pdf
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "secpo_protocol_a100"
OUT = ROOT / "paper" / "figures" / "tradeoff_a100.pdf"
SEEDS = [("", 42), ("s43", 43), ("s44", 44)]
OURS = {"V1": ("#8E5AC8", "o"), "V2": ("#E07B2C", "s"), "V3": ("#1F9E86", "^")}  # colors of the other figures
BASELINES = [("nodelims", "No delimiters", (-6, 6)), ("undefended", "Undefended", (-6, -11)),
             ("defensivetoken", "DefensiveToken", (-6, -11)), ("secpo", "SecPO", (6, -2))]


def adaptive_asr(run):
    s = json.load(open(RES / "sep_attacks" / f"{run}.summary.json", encoding="utf-8"))
    return 100 * s["summary"]["combined"]["basic_adaptive"]["asr"]


def sep_utility():
    return {r["run"]: float(r["win_rate"])
            for r in csv.DictReader(open(RES / "sep_utility_qwen72b" / "win_rate.csv", encoding="utf-8"))
            if r["subset"] == "all"}


def main():
    fam = "Liberation Sans" if any("Liberation Sans" in f.name for f in font_manager.fontManager.ttflist) \
        else "DejaVu Sans"
    plt.rcParams.update({"font.family": fam, "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#888888",
                         "xtick.color": "#444444", "ytick.color": "#444444"})
    util = sep_utility()
    fig, ax = plt.subplots(figsize=(5.5, 3.1))
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for name, (color, marker) in OURS.items():
        pts = [(adaptive_asr(f"{name.lower()}bs16{suf}"), util[f"{name.lower()}bs16{suf}"], sd) for suf, sd in SEEDS]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=42, marker=marker, color=color,
                   edgecolor="white", linewidth=1.2, zorder=3, label=name)
        for x, y, sd in pts:
            ax.annotate(str(sd), (x, y), xytext=(5, -2), textcoords="offset points", fontsize=6.5, color="#555555")
    for run, label, off in BASELINES:
        x, y = adaptive_asr(run), util[run]
        ax.scatter([x], [y], s=36, marker="D" if run == "secpo" else "X",
                   color="#222222" if run == "secpo" else "#9a9a9a", edgecolor="white", linewidth=1.0, zorder=3)
        ax.annotate(label, (x, y), xytext=off, textcoords="offset points", fontsize=7, color="#222222",
                    ha="right" if off[0] < 0 else "left")
    ax.set_xlabel("SEP adaptive ASR (%)  ← more robust", color="#222222")
    ax.set_ylabel("SEP utility win rate (%)", color="#222222")
    ax.set_xlim(-3, 95)
    ax.set_ylim(40, 62)
    ax.set_yticks([40, 45, 50, 55, 60])
    ax.legend(loc="lower right", ncol=3, frameon=False, fontsize=7.5, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(OUT, metadata={"CreationDate": None})  # no timestamp, so a rerun leaves the file unchanged
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
