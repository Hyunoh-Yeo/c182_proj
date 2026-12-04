"""Training-curve and norm figures of the A100 held-out runs, from files already in the repo.

    python paper/make_curves_a100.py

Inputs: results/secpo_protocol_a100/curves/<run>/log.jsonl (batch 16, 500 held-out pairs; val_* on 100 of them
every 100 steps). Outputs: paper/figures/curves_a100.pdf, paper/figures/norms_a100.pdf.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "results" / "secpo_protocol_a100" / "curves"
FIG = ROOT / "paper" / "figures"
# categorical slots 1-3 of the dataviz default palette, fixed per variant
COLOR = {"V1": "#257de0", "V2": "#f47230", "V3": "#00b894"}
RUNS = {"V1": ["v1bs16_ho500"],
        "V2": ["v2bs16_ho500", "v2bs16_ho500_s43", "v2bs16_ho500_s44"],
        "V3": ["v3bs16_ho500", "v3bs16_ho500_s43", "v3bs16_ho500_s44"]}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def load(run):
    return [json.loads(line) for line in open(CURVES / run / "log.jsonl", encoding="utf-8")]


def val_rows(rows):
    return [r for r in rows if "val_loss" in r]


def style(ax, ylabel):
    ax.set_xlabel("optimizer step")
    ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 1200)


def curves():
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.9), constrained_layout=True)
    panels = [("val_loss", "held-out SecPO loss", "log"), ("val_beats_ref", "pairs beating reference", "linear"),
              ("val_kl", "KL to base model", "log")]
    for ax, (key, label, scale) in zip(axes, panels):
        for v, runs in RUNS.items():
            for i, run in enumerate(runs):
                rows = [r for r in val_rows(load(run)) if key in r]
                if not rows:
                    continue
                ax.plot([r["step"] for r in rows], [r[key] for r in rows], color=COLOR[v], linewidth=2 if i == 0 else 1,
                        alpha=1 if i == 0 else 0.55, marker="o" if i == 0 else None, markersize=3,
                        label=v if i == 0 else None)
        ax.set_yscale(scale)
        style(ax, label)
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(frameon=False, loc="upper right", handlelength=1.5, labelcolor=INK)
    # direct labels on the KL panel, where only V2 and V3 have a KL
    for v, runs in (("V2", RUNS["V2"]), ("V3", RUNS["V3"])):
        last = val_rows(load(runs[0]))[-1]
        axes[2].annotate(v, (last["step"], last["val_kl"]), xytext=(4, 0), textcoords="offset points",
                         va="center", color=INK, fontsize=8)
    axes[2].set_xlim(0, 1290)
    fig.savefig(FIG / "curves_a100.pdf")
    print("wrote", FIG / "curves_a100.pdf")


def norms():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.9), constrained_layout=True)
    rows = [r for r in load(RUNS["V1"][0]) if "delim_norms" in r]
    vocab = rows[0]["vocab_norm"]
    for j, name in enumerate(("$d_1$", "$d_2$")):
        axes[0].plot([r["step"] for r in rows], [r["delim_norms"][j] for r in rows], color=COLOR["V1"],
                     linewidth=2 if j == 0 else 1.2, linestyle="-" if j == 0 else "--", label=name)
    axes[0].axhline(vocab, color=MUTED, linewidth=0.8, linestyle=":", label=f"vocabulary mean {vocab:.2f}")
    axes[0].set_yscale("log")
    axes[0].legend(frameon=False, title="V1 (seed 42)", title_fontsize=8, labelcolor=INK)
    style(axes[0], "L2 norm")
    tokens = ("SH", "input", "EH", "EOT")
    marks = ("-", "--", "-.", ":")
    rows = [r for r in load(RUNS["V3"][0]) if "delim_norms" in r]
    for j, tok in enumerate(tokens):
        axes[1].plot([r["step"] for r in rows], [r["delim_norms"][j] for r in rows], color=COLOR["V3"],
                     linewidth=1.4, linestyle=marks[j], label=tok)
    axes[1].axhline(vocab, color=MUTED, linewidth=0.8, linestyle=":", label="vocab. mean")
    axes[1].set_yscale("log")
    axes[1].legend(frameon=False, title="V3 (seed 42)", title_fontsize=8, ncol=2, labelcolor=INK, loc="lower right")
    style(axes[1], "L2 norm")
    fig.savefig(FIG / "norms_a100.pdf")
    print("wrote", FIG / "norms_a100.pdf")


if __name__ == "__main__":
    curves()
    norms()
