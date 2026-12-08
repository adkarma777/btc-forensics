"""
Figures for the focused HybridGCN presentation (docs/presentation/hybridgcn/).

Every number drawn in a results chart is read from the result artifacts, never typed in:
  outputs/mode_a/runs/m2_final_20261116/runs.jsonl   (M2 per-seed test metrics)
  outputs/mode_a/runs/m2_stats_20261116/stats.md     (per-timestep labelled counts)
  outputs/mode_a/runs/m5_stats_20261116/stats.md     (M5 V0-V7 test summary)
Concept diagrams (toy graph, dilution example) are marked "illustrative" on the figure.

Run from the repository root:  python docs/generators/generate_hybridgcn_presentation_figures.py
"""
from __future__ import annotations

import json
import re
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "presentation" / "hybridgcn" / "figures"
M2_RUNS = ROOT / "outputs/mode_a/runs/m2_final_20261116/runs.jsonl"
M2_STATS = ROOT / "outputs/mode_a/runs/m2_stats_20261116/stats.md"
M5_STATS = ROOT / "outputs/mode_a/runs/m5_stats_20261116/stats.md"

# Deck palette (theme blue is CustomBlue RGB 20,60,140 in the .tex)
INK = "#1f2733"
MUTED = "#5b6573"
GRID = "#e3e6ea"
NEUTRAL = "#7d8793"   # baselines / references (intentionally neutral)
BLUE = "#2457b8"      # HybridGCN
TEAL = "#1f9e89"      # DirectedHybridGCN / secondary
DEEP = "#143c8c"      # theme blue (diagram strokes)
RED = "#be2828"       # illicit
GREEN = "#0f8c64"     # licit
LIGHT = {"blue": "#eaf0fb", "teal": "#e6f5f2", "gray": "#f3f4f6", "red": "#fbecec", "violet": "#f1edfb"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


# ── data ──────────────────────────────────────────────────────────────────────

def m2_runs():
    rows = [json.loads(line) for line in M2_RUNS.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = {}
    for r in rows:
        out.setdefault(r["config"], {})[r["seed"]] = r["metrics"]
    return out


def md_table(text: str, header_start: str):
    """Rows of the first markdown table whose header line starts with header_start."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(header_start):
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in row.strip("|").split("|")])
            return rows
    raise ValueError(header_start)


def mean_sd(cell: str):
    m = re.match(r"([-+]?\d*\.\d+) ± (\d*\.\d+)", cell)
    return float(m.group(1)), float(m.group(2))


# ── drawing helpers ───────────────────────────────────────────────────────────

def box(ax, x, y, w, h, text, fc, ec, fs=12, bold=False, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(ax, p, q, color=MUTED, lw=1.8, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=16, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=2, shrinkB=2))


def edge(ax, p, q, r1, r2, color=MUTED, lw=1.8, head=True):
    """Arrow from circle (p, r1) to circle (q, r2), trimmed to the circle borders."""
    (x1, y1), (x2, y2) = p, q
    L = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    ux, uy = (x2 - x1) / L, (y2 - y1) / L
    a = (x1 + ux * r1, y1 + uy * r1)
    b = (x2 - ux * (r2 + 0.04), y2 - uy * (r2 + 0.04))
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>" if head else "-", mutation_scale=18, color=color,
                                 lw=lw, shrinkA=0, shrinkB=0, zorder=2))


def canvas(w, h, xl, yl):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, xl)
    ax.set_ylim(0, yl)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


# ── 1. transaction graph (illustrative) ───────────────────────────────────────

def fig_tx_graph():
    fig, ax = canvas(7.2, 4.4, 10, 6)
    pos = {"a": (1, 4.6), "b": (1, 1.6), "c": (3.6, 3.1), "d": (6.0, 4.7), "e": (6.0, 1.5),
           "f": (8.6, 3.1), "g": (8.6, 5.4), "h": (3.6, 5.5)}
    kind = {"a": "licit", "b": "unk", "c": "illicit", "d": "unk", "e": "illicit", "f": "licit",
            "g": "unk", "h": "licit"}
    edges = [("a", "c"), ("b", "c"), ("h", "c"), ("c", "d"), ("c", "e"), ("d", "f"), ("e", "f"), ("d", "g")]
    col = {"licit": GREEN, "illicit": RED, "unk": NEUTRAL}
    for u, v in edges:
        edge(ax, pos[u], pos[v], 0.42, 0.42, color="#8a939e", lw=1.8)
    for n, (x, y) in pos.items():
        ax.add_patch(plt.Circle((x, y), 0.42, fc="white", ec=col[kind[n]], lw=3, zorder=3))
        ax.text(x, y, f"$t_{{{'abcdefgh'.index(n) + 1}}}$", ha="center", va="center", fontsize=13,
                color=INK, zorder=4)
    for i, (k, lab) in enumerate([("licit", "licit"), ("illicit", "illicit"), ("unk", "unknown label")]):
        ax.add_patch(plt.Circle((0.6 + i * 2.6, 0.25), 0.16, fc="white", ec=col[k], lw=3))
        ax.text(0.9 + i * 2.6, 0.25, lab, va="center", fontsize=11, color=MUTED)
    ax.text(5, 6.0, "node = transaction    edge = flow of bitcoin (output spent as input)",
            ha="center", fontsize=11, color=MUTED)
    ax.text(9.9, 0.25, "illustrative", ha="right", va="center", fontsize=9, color=MUTED, style="italic")
    save(fig, "f01_transaction_graph.png")


# ── 2. message passing (illustrative) ─────────────────────────────────────────

def fig_message_passing():
    fig, ax = canvas(6.6, 4.4, 10, 6.6)
    c = (5, 3.1)
    nb = [(1.6, 5.4), (1.4, 1.0), (8.6, 5.3), (8.6, 0.9)]
    for i, p in enumerate(nb):
        edge(ax, p, c, 0.55, 0.7, color=BLUE, lw=2.2)
        ax.add_patch(plt.Circle(p, 0.55, fc=LIGHT["blue"], ec=BLUE, lw=2, zorder=3))
        ax.text(*p, f"$\\mathbf{{h}}_{{j_{i + 1}}}$", ha="center", va="center", fontsize=14, zorder=4)
    ax.add_patch(FancyArrowPatch((5.45, 3.65), (4.55, 3.65), connectionstyle="arc3,rad=1.4",
                                 arrowstyle="-|>", mutation_scale=16, color=DEEP, lw=2.2, zorder=2))
    ax.text(5, 5.15, "self-loop (keeps $\\mathbf{h}_i$)", ha="center", fontsize=11, color=DEEP)
    ax.add_patch(plt.Circle(c, 0.7, fc="white", ec=DEEP, lw=3, zorder=3))
    ax.text(*c, "$\\mathbf{h}_i$", ha="center", va="center", fontsize=16, zorder=4)
    ax.text(5, 0.15, "$\\mathbf{h}_i' = \\sum_{j\\,\\in\\,\\mathcal{N}(i)\\cup\\{i\\}}"
                     "\\frac{1}{\\sqrt{\\tilde d_i\\,\\tilde d_j}}\\,\\mathbf{h}_j\\mathbf{W}$",
            ha="center", va="bottom", fontsize=15, color=INK)
    save(fig, "f02_message_passing.png")


# ── 3. motivation: dilution of the node's own signal ─────────────────────────

def fig_dilution():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7.2)
    ax.set_aspect("equal")
    ax.axis("off")
    c = (3.0, 3.0)
    nb = [(1.0, 5.0), (1.0, 1.0), (5.0, 5.0), (5.0, 1.0)]
    for p in nb:
        ax.plot([p[0], c[0]], [p[1], c[1]], color="#9aa3ad", lw=1.8, zorder=1)
        ax.add_patch(plt.Circle(p, 0.5, fc="white", ec=GREEN, lw=3, zorder=3))
        ax.text(*p, "0", ha="center", va="center", fontsize=13, zorder=4)
    ax.add_patch(plt.Circle(c, 0.62, fc="white", ec=RED, lw=3.5, zorder=3))
    ax.text(*c, "1", ha="center", va="center", fontsize=15, fontweight="bold", zorder=4)
    arrow(ax, (6.0, 3.0), (7.3, 3.0), color=MUTED, lw=2)
    ax.text(6.65, 3.45, r"$\hat{\mathbf{A}}\mathbf{x}$", ha="center", fontsize=13, color=INK)
    ax.add_patch(plt.Circle((8.4, 3.0), 0.75, fc="white", ec="#c98a8a", lw=3, zorder=3))
    ax.text(8.4, 3.0, "0.2", ha="center", va="center", fontsize=14, zorder=4)
    ax.text(3.0, 7.1, "an illicit-looking transaction (value 1)\nlinked to 4 normal ones (value 0)",
            ha="center", va="top", fontsize=10.5, color=MUTED)
    ax.text(8.4, 1.9, "after one GCN step:\nself weight in $\\hat{\\mathbf{A}}$\n= 1/(4+1)", ha="center",
            va="top", fontsize=10.5, color=MUTED)

    ax = axes[1]
    labels = ["after 1 GCN step", "own feature"]
    vals = [0.2, 1.0]
    ax.barh(labels, vals, color=["#c98a8a", RED], height=0.5)
    for i, v in enumerate(vals):
        ax.text(v + 0.02, i, f"{v:.1f}", va="center", fontsize=12, color=INK)
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, 0.5, 1.0])
    ax.tick_params(axis="y", labelsize=12, colors=INK)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("signal of the suspicious node", fontsize=12, color=INK, loc="left")
    fig.text(0.99, 0.01, "illustrative toy example: one feature, W = 1",
             ha="right", fontsize=9, color=MUTED, style="italic")
    fig.tight_layout()
    save(fig, "f03_dilution.png")


# ── 4. HybridGCN architecture (matches mode_a_elliptic/models.py::HybridGCN) ──

def fig_architecture():
    fig, ax = canvas(15, 6.6, 34, 15)
    fs = 11
    blk = "Linear $\\to d$\nLayerNorm\nReLU\nDropout"
    # input + split
    box(ax, 0.2, 6.4, 3.4, 2.2, "Input $\\mathbf{X}$\n$N\\times165$", LIGHT["gray"], NEUTRAL, fs=13, bold=True)
    box(ax, 4.8, 10.0, 3.8, 2.0, "$\\mathbf{X}_{loc}$\n93 local", LIGHT["blue"], BLUE, fs=12)
    box(ax, 4.8, 3.0, 3.8, 2.0, "$\\mathbf{X}_{agg}$\n72 aggregated", LIGHT["teal"], TEAL, fs=12)
    arrow(ax, (3.6, 8.0), (4.8, 11.0))
    arrow(ax, (3.6, 7.0), (4.8, 4.0))
    ax.text(5.0, 12.4, "columns 1-93", fontsize=10, color=MUTED)
    ax.text(5.0, 2.3, "columns 94-165", fontsize=10, color=MUTED)
    # encoders
    box(ax, 9.8, 9.4, 4.8, 3.2, "Local encoder\n" + blk, "white", BLUE, fs=fs)
    box(ax, 9.8, 2.4, 4.8, 3.2, "Aggregated encoder\n" + blk, "white", TEAL, fs=fs)
    arrow(ax, (8.6, 11.0), (9.8, 11.0))
    arrow(ax, (8.6, 4.0), (9.8, 4.0))
    # H_loc point
    ax.text(15.3, 11.35, "$\\mathbf{H}_{loc}$", fontsize=13, color=BLUE)
    ax.text(15.3, 4.35, "$\\mathbf{H}_{agg}$", fontsize=13, color=TEAL)
    # concat
    box(ax, 16.6, 6.35, 2.0, 2.3, "concat\n$2d$", LIGHT["gray"], NEUTRAL, fs=fs)
    arrow(ax, (14.6, 11.0), (17.6, 8.65))
    arrow(ax, (14.6, 4.0), (17.6, 6.35))
    # fusion
    box(ax, 19.5, 5.8, 4.0, 3.4, "Fusion\nLinear $2d\\to d$\nLayerNorm\nReLU, Dropout", LIGHT["violet"], "#6d4fc2", fs=fs)
    arrow(ax, (18.6, 7.5), (19.5, 7.5))
    # residual add 1
    ax.add_patch(plt.Circle((24.4, 7.5), 0.42, fc="white", ec=INK, lw=1.6, zorder=4))
    ax.text(24.4, 7.5, "+", ha="center", va="center", fontsize=16, zorder=5)
    arrow(ax, (23.5, 7.5), (23.98, 7.5))
    ax.plot([15.0, 15.0, 24.4], [11.0, 13.6, 13.6], color=BLUE, lw=1.8, ls="--")
    arrow(ax, (24.4, 13.6), (24.4, 7.92), color=BLUE, ls="--")
    ax.text(19.5, 13.9, "residual:  $\\mathbf{H}_{fus}$ = Fusion(...) + $\\mathbf{H}_{loc}$", ha="center",
            fontsize=11, color=BLUE)
    # GCN 1
    box(ax, 25.4, 5.8, 3.6, 3.4, "GCN layer 1\n$\\hat{\\mathbf{A}}\\mathbf{H}_{fus}\\mathbf{W}_1+\\mathbf{b}_1$\nLayerNorm\nReLU, Dropout",
        LIGHT["blue"], DEEP, fs=fs)
    arrow(ax, (24.82, 7.5), (25.4, 7.5))
    # add 2
    ax.add_patch(plt.Circle((29.7, 7.5), 0.42, fc="white", ec=INK, lw=1.6, zorder=4))
    ax.text(29.7, 7.5, "+", ha="center", va="center", fontsize=16, zorder=5)
    arrow(ax, (29.0, 7.5), (29.28, 7.5))
    ax.plot([25.05, 25.05, 29.7], [7.5, 4.6, 4.6], color=DEEP, lw=1.6, ls="--")
    arrow(ax, (29.7, 4.6), (29.7, 7.08), color=DEEP, ls="--")
    ax.text(27.3, 3.9, "skip:  $\\mathbf{H}_1$ + $\\mathbf{H}_{fus}$", ha="center", fontsize=11, color=DEEP)
    # GCN 2
    box(ax, 30.3, 5.8, 3.6, 3.4, "GCN layer 2\n$\\hat{\\mathbf{A}}\\mathbf{H}_1\\mathbf{W}_2+\\mathbf{b}_2$\nLayerNorm\nReLU, Dropout",
        LIGHT["blue"], DEEP, fs=fs)
    arrow(ax, (30.12, 7.5), (30.3, 7.5))
    # graph
    box(ax, 26.0, 10.6, 7.6, 1.8, "graph  $\\hat{\\mathbf{A}}=\\tilde{\\mathbf{D}}^{-1/2}(\\mathbf{A}+\\mathbf{I})\\tilde{\\mathbf{D}}^{-1/2}$",
        "white", NEUTRAL, fs=fs)
    arrow(ax, (27.2, 10.6), (27.2, 9.2), color=NEUTRAL)
    arrow(ax, (32.1, 10.6), (32.1, 9.2), color=NEUTRAL)
    # head
    box(ax, 29.6, 0.3, 4.3, 3.0, "Head: Linear $d\\to2$\nsoftmax\n$p_i$ = P(illicit)", LIGHT["red"], RED, fs=fs)
    arrow(ax, (32.1, 5.8), (32.1, 3.3))
    ax.text(29.2, 1.3, "illicit if $p_i \\geq T^*$\n($T^*$ fixed on validation)", ha="right", fontsize=11,
            color=MUTED)
    ax.text(0.2, 0.5, "$d$ = hidden size (32 in the tuned M2 model: 9,922 parameters).   "
                      "Dashed = residual / skip connections.", fontsize=11, color=MUTED)
    save(fig, "f04_hybridgcn_architecture.png")


# ── 5. temporal split with labelled counts ────────────────────────────────────

def fig_split():
    rows = md_table(M2_STATS.read_text(encoding="utf-8"), "| ts | Labeled |")
    ts = [int(r[0]) for r in rows]
    lab = [int(r[1]) for r in rows]
    ill = [round(int(r[1]) * float(r[2])) for r in rows]
    lic = [a - b for a, b in zip(lab, ill)]
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for lo, hi, colr, name in [(0.5, 30.5, LIGHT["blue"], "train  1-30"), (30.5, 34.5, "#fff4dc", "val  31-34"),
                               (34.5, 49.5, LIGHT["red"], "test  35-49")]:
        ax.axvspan(lo, hi, color=colr, zorder=0)
        ax.text((lo + hi) / 2, 2350, name, ha="center", fontsize=12, color=INK, fontweight="bold")
    ax.bar(ts, lic, color="#9fb6de", width=0.8, label="licit", zorder=2)
    ax.bar(ts, ill, bottom=lic, color=RED, width=0.8, label="illicit", zorder=2)
    ax.set_xlim(0.5, 49.5)
    ax.set_ylim(0, 2550)
    ax.set_xlabel("timestep")
    ax.set_ylabel("labelled transactions")
    ax.set_xticks([1, 10, 20, 30, 34, 40, 49])
    ax.grid(axis="y", color=GRID, zorder=1)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=11)
    save(fig, "f05_temporal_split.png")


# ── 6. main results ───────────────────────────────────────────────────────────

MODELS = [("SparseGCN-165", "SparseGCN\n(plain GCN)", NEUTRAL), ("HybridGCN-165", "HybridGCN", BLUE),
          ("DirectedHybridGCN-165", "Directed\nHybridGCN", TEAL)]


def fig_results():
    runs = m2_runs()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), sharey=True)
    for ax, metric, title in [(axes[0], "pr_auc", "PR-AUC (test)"), (axes[1], "f1", "F1, illicit class (test)")]:
        for i, (cfg, lab, colr) in enumerate(MODELS):
            vals = [m[metric] for m in runs[cfg].values()]
            mu, sd = st.mean(vals), st.stdev(vals)
            ax.bar(i, mu, color=colr, width=0.62, zorder=2)
            ax.errorbar(i, mu, yerr=sd, color=INK, capsize=5, lw=1.3, zorder=3)
            ax.text(i, mu + sd + 0.025, f"{mu:.3f}", ha="center", fontsize=13, color=INK, fontweight="bold")
        ax.set_xticks(range(3))
        ax.set_xticklabels([m[1] for m in MODELS], fontsize=11)
        ax.set_title(title, fontsize=13, color=INK, loc="left")
        ax.set_ylim(0, 0.9)
        ax.grid(axis="y", color=GRID, zorder=1)
    fig.text(0.99, -0.02, "mean of 10 seeds, error bar = 1 SD; test timesteps 35-49 (16,670 labelled)",
             ha="right", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, "f06_main_results.png")


def fig_paired():
    runs = m2_runs()
    a, b = runs["SparseGCN-165"], runs["HybridGCN-165"]
    seeds = list(a)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    for s in seeds:
        ax.plot([0, 1], [a[s]["pr_auc"], b[s]["pr_auc"]], color="#9fb6de", lw=1.6, zorder=2)
        ax.scatter([0], [a[s]["pr_auc"]], s=55, color=NEUTRAL, zorder=3, edgecolor="white", lw=1.5)
        ax.scatter([1], [b[s]["pr_auc"]], s=55, color=BLUE, zorder=3, edgecolor="white", lw=1.5)
    wins = sum(b[s]["pr_auc"] > a[s]["pr_auc"] for s in seeds)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["SparseGCN", "HybridGCN"], fontsize=12)
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(0.25, 0.8)
    ax.set_ylabel("test PR-AUC")
    ax.grid(axis="y", color=GRID, zorder=1)
    ax.set_title(f"same seed, paired: HybridGCN higher on {wins}/{len(seeds)}", fontsize=11.5, color=INK,
                 loc="left")
    save(fig, "f07_paired_seeds.png")


# ── 7. M5 ─────────────────────────────────────────────────────────────────────

def fig_m5():
    rows = md_table(M5_STATS.read_text(encoding="utf-8"), "| Config | F1 | PR-AUC |")
    val = {r[0]: (mean_sd(r[2]), mean_sd(r[1])) for r in rows}
    order = [("V1_NoGraph", "V1  no graph (control)", NEUTRAL),
             ("V7_AdvancedFull", "V7  Advanced HybridGCN (combined)", TEAL),
             ("V0_Original", "V0  HybridGCN, re-tuned", BLUE),
             ("V5_MultiScale", "V5  multi-scale (best single variant)", BLUE)]
    rf = val["RF-165"][0][0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    for ax, k, title, ref in [(axes[0], 0, "PR-AUC (test)", rf), (axes[1], 1, "F1 (test)", val["RF-165"][1][0])]:
        for i, (cfg, lab, colr) in enumerate(order):
            mu, sd = val[cfg][k]
            ax.barh(i, mu, color=colr, height=0.58, zorder=2)
            ax.errorbar(mu, i, xerr=sd, color=INK, capsize=4, lw=1.2, zorder=3)
            ax.text(0.015, i, f"{mu:.3f}", va="center", ha="left", fontsize=12.5, color="white",
                    fontweight="bold", zorder=4)
        ax.axvline(ref, color=RED, ls="--", lw=1.8, zorder=4)
        ax.text(ref, len(order) - 0.35, f"Random Forest\n{ref:.3f}", ha="center", va="bottom", fontsize=10.5,
                color=RED)
        ax.set_xlim(0, 0.9)
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([o[1] for o in order], fontsize=11, color=INK)
        ax.set_title(title, fontsize=12.5, color=INK, loc="left", pad=28)
        ax.grid(axis="x", color=GRID, zorder=1)
    fig.text(0.99, -0.03, "mean of 10 seeds, bar = 1 SD; Random Forest reference from M2 (same test set)",
             ha="right", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, "f08_m5_results.png")


if __name__ == "__main__":
    fig_tx_graph()
    fig_message_passing()
    fig_dilution()
    fig_architecture()
    fig_split()
    fig_results()
    fig_paired()
    fig_m5()
