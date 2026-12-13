"""Prompt layouts of V1, V2 and V3 (Figure 1), in the style of the milestone's method figure (paper/make_figures.py at commit 4e47c71).

    python paper/make_method_variants.py
Output: paper/figures/method_variants.pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

FIG = Path(__file__).resolve().parents[1] / "paper" / "figures"
BLUE, ORANGE, INK, MUTED = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"  # as the first draft's make_figures.py
plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})

STYLE = {
    "tmpl": ("#f0efec", INK, "chat-template header (frozen)"),
    "trusted": ("#cde2fb", INK, "trusted instruction"),
    "data": ("#fbd9cb", INK, "untrusted data (may hold an injection)"),
    "train": (BLUE, "white", "trained embedding (the only trained parameters)"),
    "out": ("white", INK, "generated response"),
}
WIDTH = {"instruction": 1.5, "untrusted data": 2.0, "response": 1.25, "$d_1$": 0.5, "$d_2$": 0.5,
         "assistant": 1.15, "BOS": 0.7, "EOT": 0.6}
V2 = [("BOS", "tmpl"), ("user", "tmpl"), ("instruction", "trusted"), ("input", "train"),
      ("untrusted data", "data"), ("EOT", "train"), ("assistant", "tmpl"), ("response", "out")]
ROWS = [("V1", [("BOS", "tmpl"), ("user", "tmpl"), ("instruction", "trusted"), ("input", "tmpl"),
                ("$d_1$", "train"), ("untrusted data", "data"), ("$d_2$", "train"), ("assistant", "tmpl"),
                ("response", "out")], None),
        ("V2", V2, None),
        ("V3", V2, "+ KL to the base model")]


def main():
    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    gap, h, right = 0.08, 0.5, 0.0
    for r, (name, spans, tag) in enumerate(ROWS):
        y = -0.8 * r
        x = 0.0
        for text, kind in spans:
            w = WIDTH.get(text, 0.8)
            face, color, _ = STYLE[kind]
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=face,
                                        ec=MUTED if kind == "out" else face, lw=0.8,
                                        ls="--" if kind == "out" else "-"))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=8.5,
                    style="italic" if kind == "tmpl" else "normal")
            if kind == "data":
                data = (x, w)
            x += w + gap
        x -= gap
        right = max(right, x)
        ax.text(-0.15, y + h / 2, name, ha="right", va="center", fontsize=9, fontweight="bold", color=INK)
        if tag:
            ax.text(x + 0.12, y + h / 2, tag, ha="left", va="center", fontsize=8, color=MUTED)
    ax.plot([0, right], [0.72, 0.72], color=MUTED, lw=0.8)
    ax.text(right / 2, 0.8, "frozen Llama-3.1-8B-Instruct reads the whole sequence; no model weight changes",
            ha="center", va="bottom", fontsize=8, color=MUTED)
    y_last = -0.8 * (len(ROWS) - 1)
    ax.text(data[0] + data[1] / 2, y_last - 0.08, "attacker controls only this span", ha="center", va="top",
            fontsize=8, color=ORANGE)
    keys = ["trusted", "data", "train", "tmpl"]
    handles = [plt.Rectangle((0, 0), 1, 1, fc=STYLE[k][0], ec=MUTED if k == "tmpl" else STYLE[k][0], lw=0.5)
               for k in keys]
    ax.legend(handles, [STYLE[k][2] for k in keys], ncol=2, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, 0.06), fontsize=8, handlelength=1.2, columnspacing=1.5)
    ax.set_xlim(-0.55, right + 1.6)
    ax.set_ylim(y_last - 0.55, 1.1)
    ax.axis("off")
    fig.savefig(FIG / "method_variants.pdf", bbox_inches="tight", pad_inches=0.02)
    print("wrote", FIG / "method_variants.pdf")


if __name__ == "__main__":
    main()
