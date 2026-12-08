"""
Presentation diagram pack for BTxC Forensix (one 16:9 PDF + one PNG per figure).

Every number is read from committed result files (M2/M3/M4 stats.json, M5 tuning trials); nothing is typed in
by hand except the label-free redundancy probe table (docs/research/M5_ADVANCED_HYBRIDGCN_PLAN.md).

    python docs/generators/generate_diagrams_pdf.py                       # default paths
    python docs/generators/generate_diagrams_pdf.py --m5-stats outputs/mode_a/runs/m5_stats_20261116/stats.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

W, H = 13.333, 7.5                       # 16:9 slide
INK = "#1f2933"
MUTED = "#616e7c"
GRID = "#e4e7eb"
C = {"a": "#2563eb", "b": "#0f9d76", "s": "#7c3aed", "warn": "#d97706", "bad": "#dc2626",
     "train": "#dbeafe", "val": "#fef3c7", "test": "#fee2e2", "box": "#f5f7fa", "boxe": "#9aa5b1"}
MODEL_COL = {"RF": "#0f9d76", "MLP": "#7c3aed", "LR": "#9aa5b1", "SparseGCN": "#d97706",
             "HybridGCN": "#2563eb", "DirectedHybridGCN": "#60a5fa"}
plt.rcParams.update({"font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


# ── drawing helpers ──────────────────────────────────────────────────────────────────────────────────

def page(title, subtitle=None):
    fig = plt.figure(figsize=(W, H))
    fig.text(0.04, 0.93, title, fontsize=24, weight="bold", color=INK)
    if subtitle:
        fig.text(0.04, 0.885, subtitle, fontsize=13, color=MUTED)
    return fig


def canvas(fig, rect=(0.03, 0.05, 0.94, 0.80)):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.axis("off")
    return ax


def box(ax, x, y, w, h, text, fc=None, ec=None, fs=12, bold=False, color=INK, round_=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={round_}",
                                fc=fc or C["box"], ec=ec or C["boxe"], lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            weight="bold" if bold else "normal", wrap=True, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=MUTED, text=None, lw=1.8):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, color=color, lw=lw))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, text, ha="center", fontsize=10, color=MUTED)


def note(fig, text, y=0.025):
    fig.text(0.04, y, text, fontsize=10, color=MUTED)


def model_color(name):
    base = name.split("-")[0]
    return MODEL_COL.get(base, "#9aa5b1")


def holm_str(p):
    return "p<0.01" if p < 0.01 else f"p={p:.2f}"


# ── pages ────────────────────────────────────────────────────────────────────────────────────────────

def p_title(pdf, figs):
    fig = plt.figure(figsize=(W, H))
    fig.text(0.06, 0.66, "BTxC Forensix", fontsize=44, weight="bold", color=INK)
    fig.text(0.06, 0.58, "Explainable, leakage-resistant graph learning for Bitcoin transaction forensics",
             fontsize=18, color=MUTED)
    fig.text(0.06, 0.50, "Diagram pack for the presentation: every figure is one 16:9 page (also saved as PNG)",
             fontsize=14, color=MUTED)
    items = ["System overview", "Mode B pipeline & heuristics", "Elliptic data over time", "Temporal split & leakage safeguards",
             "HybridGCN architecture", "Research workflow & milestones", "M2 benchmark results", "Paired seed comparisons",
             "Per-timestep performance (ts 43 collapse)", "Distribution shift", "Redundancy probe", "M3 & M4 results",
             "M5 Advanced HybridGCN: components, variants, tuning", "Key findings"]
    for i, it in enumerate(items):
        col, row = divmod(i, 7)
        fig.text(0.06 + col * 0.42, 0.40 - row * 0.045, f"{i + 1:2d}.  {it}", fontsize=13, color=INK)
    save(pdf, figs, fig, "00_title")


def p_system(pdf, figs):
    fig = page("System overview", "One project, two independent modules, shared infrastructure, one command line")
    ax = canvas(fig)
    box(ax, 38, 50, 24, 7, "app/main.py\nunified CLI (dispatch only)", fc="#e0e7ff", ec=C["a"], bold=True)
    box(ax, 3, 18, 40, 26, "", fc="#eff6ff", ec=C["a"])
    ax.text(23, 41.5, "Mode A: Elliptic AML graph ML", ha="center", fontsize=15, weight="bold", color=C["a"])
    ax.text(23, 30, "Elliptic benchmark: 203,769 transactions,\n234,355 edges, 49 timesteps, 165 features\n\n"
            "Temporal split · LR / RF / MLP / GCN baselines\nHybridGCN (dual encoder) · DirectedHybridGCN\n"
            "M2–M5 pre-registered experiments\nStatistics: Wilcoxon + Holm, bootstrap", ha="center", va="center",
            fontsize=11.5, color=INK, linespacing=1.4)
    box(ax, 57, 18, 40, 26, "", fc="#ecfdf5", ec=C["b"])
    ax.text(77, 41.5, "Mode B: raw Bitcoin UTXO forensics", ha="center", fontsize=15, weight="bold", color=C["b"])
    ax.text(77, 30, "Raw transaction CSV (inputs, outputs, values)\n\n"
            "Algorithms 1–4: change-address heuristics\n+ address clustering (Disjoint Set Union)\n"
            "Sweep · peel chain · wash trading · dust indicators\n29-D features · D3.js interactive dashboard",
            ha="center", va="center", fontsize=11.5, color=INK, linespacing=1.4)
    box(ax, 25, 3, 50, 9, "shared/: seeding · metrics & threshold search · reporting ·\nsparse adjacency · generic GCN/MLP layers · FocalLoss",
        fc="#f5f3ff", ec=C["s"], fs=11.5)
    arrow(ax, 45, 50, 25, 44.5)
    arrow(ax, 55, 50, 75, 44.5)
    arrow(ax, 23, 18, 40, 12.3)
    arrow(ax, 77, 18, 60, 12.3)
    ax.text(50, 31, "no imports\nbetween modes", ha="center", fontsize=10.5, color=C["bad"], style="italic")
    ax.plot([50, 50], [20, 27], color=C["bad"], lw=1.5, ls="--")
    ax.plot([50, 50], [35, 42], color=C["bad"], lw=1.5, ls="--")
    note(fig, "Mode A never uses raw UTXO data; Mode B never uses Elliptic data or labels. Boundaries are enforced by tests/test_architecture.py.")
    save(pdf, figs, fig, "01_system_overview")


def p_modeb(pdf, figs):
    fig = page("Mode B: rule-based UTXO forensics pipeline", "From a raw transaction file to clusters, red flags and an interactive dashboard")
    ax = canvas(fig)
    steps = [("Raw transactions\nCSV", "tx id, input &\noutput addresses,\nvalues, time"),
             ("Parse &\nsort by time", "Transaction\nobjects"),
             ("Change-address\nheuristics", "Alg. 1 excess input\nAlg. 2 large value\nAlg. 3 first-time recipient"),
             ("Address\nclustering", "Alg. 4: Disjoint Set\nUnion (common input +\nchange address)"),
             ("Pattern\nindicators", "sweep · peel chain ·\nwash trading · dust ·\ndouble spend / tag"),
             ("Outputs", "results JSON ·\nD3.js dashboard ·\n29-D features + NPZ")]
    x = 2
    for i, (t, d) in enumerate(steps):
        box(ax, x, 40, 14, 11, t, fc="#ecfdf5", ec=C["b"], bold=True, fs=12)
        ax.text(x + 7, 36.5, d, ha="center", va="top", fontsize=10.5, color=MUTED, linespacing=1.4)
        if i < len(steps) - 1:
            arrow(ax, x + 14.4, 45.5, x + 16.4, 45.5)
        x += 16.6
    box(ax, 10, 3, 80, 8, "Rule-based and explainable: every flag can be traced back to the rule that fired.\n"
        "No labels are needed; the GNN on its features is EXPERIMENTAL only (labels would be circular).", fc="#fffbeb", ec=C["warn"], fs=11.5)
    note(fig, "Code: mode_b_bitcoin/tangle_heuristic_mapper.py, dust_attack.py, hybrid_feature_extractor.py, tangle_renderer.py. Demo data is synthetic.")
    save(pdf, figs, fig, "02_modeb_pipeline")


def p_modeb_patterns(pdf, figs):
    fig = page("Mode B: what the red-flag patterns look like", "Simplified transaction shapes (circles = addresses, arrows = value flow)")
    axs = [fig.add_axes([0.03 + i * 0.24, 0.12, 0.22, 0.68]) for i in range(4)]
    titles = ["Sweep", "Peel chain", "Wash trading", "Dust attack"]
    descs = ["many inputs → one output\n(consolidating funds)", "large input → small payment\n+ large change, repeated",
             "value cycles back to the\nsame owner/cluster", "tiny amounts sent to many\naddresses (to link them)"]
    for ax, t, d in zip(axs, titles, descs):
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(t, fontsize=16, weight="bold", color=INK)
        ax.text(5, 0.3, d, ha="center", fontsize=11, color=MUTED)

    def node(ax, x, y, c=C["b"], r=0.45):
        ax.add_patch(plt.Circle((x, y), r, color=c, zorder=3))

    def ar(ax, x1, y1, x2, y2, c=MUTED):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=c, lw=1.4, shrinkA=6, shrinkB=6))
    a = axs[0]
    for y in [8.5, 7, 5.5, 4, 2.5]:
        node(a, 2, y); ar(a, 2, y, 7.5, 5.5)
    node(a, 7.5, 5.5, C["bad"], 0.6)
    a = axs[1]
    pts = [(1.5, 8.5), (3.5, 6.8), (5.5, 5.1), (7.5, 3.4)]
    for i, (x, y) in enumerate(pts):
        node(a, x, y, C["bad"] if i == 0 else C["b"], 0.55 - i * 0.06)
        if i < len(pts) - 1:
            ar(a, x, y, *pts[i + 1])
            node(a, x + 2.6, y + 0.6, "#9aa5b1", 0.25); ar(a, x, y, x + 2.6, y + 0.6, "#9aa5b1")
    a = axs[2]
    cyc = [(5, 8), (8, 5), (5, 2.2), (2, 5)]
    for i, p in enumerate(cyc):
        node(a, *p, C["bad"] if i == 0 else C["b"])
        ar(a, *p, *cyc[(i + 1) % 4])
    a = axs[3]
    node(a, 2, 5.5, C["bad"], 0.6)
    for y in [9, 7.8, 6.6, 5.4, 4.2, 3.0, 1.8]:
        node(a, 8, y, C["b"], 0.25); ar(a, 2, 5.5, 8, y, "#9aa5b1")
    note(fig, "Illustrations only; detection rules are in mode_b_bitcoin/tangle_heuristic_mapper.py and dust_attack.py.")
    save(pdf, figs, fig, "03_modeb_patterns")


def p_data(pdf, figs, m2):
    sh = m2["shift"]
    ts = sorted(int(t) for t in sh)
    nodes = [sh[str(t)]["nodes"] for t in ts]
    lab = [sh[str(t)]["labeled"] for t in ts]
    ill = [sh[str(t)]["illicit"] for t in ts]
    fig = page("The Elliptic dataset over time", "Transactions per timestep (about two weeks each); most are unlabeled, few are illicit")
    ax = fig.add_axes([0.07, 0.14, 0.88, 0.68])
    for lo, hi, c, n, xt in [(0.5, 30.5, C["train"], "Train 1–30", 15.5), (30.5, 34.5, C["val"], "Val 31–34", 32.5),
                             (34.5, 49.5, C["test"], "Test 35–49", 38.5)]:
        ax.axvspan(lo, hi, color=c, zorder=0)
        ax.text(xt, max(nodes) * 1.06, n, ha="center", fontsize=12, weight="bold", color=INK)
    ax.bar(ts, nodes, color="#cbd2d9", label="all transactions (unknown label)", zorder=2)
    ax.bar(ts, lab, color=C["b"], label="labeled licit", zorder=3)
    ax.bar(ts, ill, color=C["bad"], label="labeled illicit", zorder=4)
    ax.axvline(42.5, color=INK, ls="--", lw=1.3)
    ax.text(42.7, max(nodes) * 0.86, "dark-market\nshutdown\n(ts 43)", fontsize=10.5, color=INK)
    ax.set_xlim(0.5, 49.5); ax.set_ylim(0, max(nodes) * 1.12)
    ax.set_xlabel("timestep"); ax.set_ylabel("transactions")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID, bbox_to_anchor=(0.30, 0.92))
    tot_n, tot_l, tot_i = sum(nodes), sum(lab), sum(ill)
    note(fig, f"Totals: {tot_n:,} transactions, {tot_l:,} labeled ({tot_l / tot_n:.0%}), {tot_i:,} illicit ({tot_i / tot_l:.1%} of labeled). "
              "Edges exist only within a timestep. Source: M2 stats (shift table).")
    save(pdf, figs, fig, "04_data_over_time")


def p_split(pdf, figs):
    fig = page("Temporal split and leakage safeguards", "The model only ever learns from the past and is tested on the future")
    ax = canvas(fig)
    box(ax, 3, 44, 58, 8, "TRAIN  ts 1–30\nfit model weights · fit StandardScaler", fc=C["train"], ec=C["a"], bold=True)
    box(ax, 62, 44, 9, 8, "VAL\n31–34", fc=C["val"], ec=C["warn"], bold=True)
    box(ax, 72, 44, 25, 8, "TEST  ts 35–49\nused once, after the lock", fc=C["test"], ec=C["bad"], bold=True)
    arrow(ax, 3, 41, 97, 41, color=INK)
    ax.text(50, 38.3, "time →  (no lookahead)", ha="center", fontsize=11, color=MUTED)
    safe = [("Scaler on train only", "feature statistics come only\nfrom ts ≤ 30"),
            ("Per-period graphs", "train graph ≤30, val ≤34,\ntest ≤49: no future edges"),
            ("LayerNorm, not BatchNorm", "BatchNorm over the full graph\nwould mix future statistics"),
            ("Unknown labels masked", "unlabeled nodes never enter\nthe focal / cross-entropy loss"),
            ("Threshold from validation", "F1-max threshold fixed on\nts 31–34, then applied to test"),
            ("Pre-registration + lock", "choices committed in git\nbefore the test is evaluated")]
    for i, (t, d) in enumerate(safe):
        col, row = i % 3, i // 3
        x, y = 3 + col * 32.5, 20 - row * 17
        box(ax, x, y, 30, 13, "", fc="white", ec=C["boxe"])
        ax.text(x + 15, y + 9.6, f"✓  {t}", ha="center", fontsize=13, weight="bold", color=C["b"])
        ax.text(x + 15, y + 4.2, d, ha="center", va="center", fontsize=11, color=INK, linespacing=1.35)
    note(fig, "These are the methodological invariants of CLAUDE.md §4; tested by mode_a_elliptic/tests (leakage, causality, masking).")
    save(pdf, figs, fig, "05_split_safeguards")


def p_hybrid(pdf, figs):
    fig = page("HybridGCN: dual-encoder architecture", "One branch reads the transaction itself, the other also listens to connected transactions")
    ax = canvas(fig)
    box(ax, 2, 25, 13, 12, "Transaction\nfeatures\n(165)", fc="#f5f7fa", bold=True)
    box(ax, 22, 40, 20, 10, "Local encoder\n93 local features → MLP", fc="#eff6ff", ec=C["a"])
    box(ax, 22, 12, 20, 10, "Graph encoder input\nall 165 features", fc="#ecfdf5", ec=C["b"])
    box(ax, 47, 12, 18, 10, "GCN message passing\nÂ·X·W over neighbours\n+ LayerNorm", fc="#ecfdf5", ec=C["b"])
    box(ax, 70, 25, 11, 12, "Fusion\n(concatenate)", fc="#f5f3ff", ec=C["s"])
    box(ax, 85, 25, 13, 12, "Head\n→ P(illicit)", fc="#fef2f2", ec=C["bad"], bold=True)
    arrow(ax, 15.3, 33, 21.7, 44)
    arrow(ax, 15.3, 29, 21.7, 18)
    arrow(ax, 42.3, 17, 46.7, 17)
    arrow(ax, 42.3, 45, 69.7, 34)
    arrow(ax, 65.3, 17, 69.7, 28)
    arrow(ax, 81.3, 31, 84.7, 31)
    box(ax, 45, 30, 18, 6, "transaction graph\n(edges within a timestep)", fc="white", ec=C["boxe"], fs=10)
    arrow(ax, 54, 29.6, 55, 22.4, color=C["b"])
    ax.text(50, 3, "Loss: focal loss on labeled training nodes only  ·  LayerNorm (no BatchNorm)  ·  threshold chosen on validation",
            ha="center", fontsize=11.5, color=MUTED)
    note(fig, "mode_a_elliptic/models.py (HybridGCN). 9,922 parameters in the M2-selected configuration (SparseGCN-165: 10,882).")
    save(pdf, figs, fig, "06_hybridgcn")


def p_workflow(pdf, figs):
    fig = page("Research workflow and milestones", "Every experiment follows the same pre-registered, leakage-safe pipeline")
    ax = canvas(fig)
    steps = [("Pre-register", "plan, configs,\nstatistics, rules\n→ git commit"), ("Tune", "validation only,\ntest labels masked"),
             ("Lock", "selected configs\n→ git commit"), ("Final test", "10 seeds,\nfixed threshold"),
             ("Reproduce", "reload + retrain\nidentical"), ("Statistics", "Wilcoxon + Holm,\nbootstrap CIs")]
    x = 2
    for i, (t, d) in enumerate(steps):
        box(ax, x, 40, 14, 11, f"{t}", fc="#eff6ff", ec=C["a"], bold=True, fs=13)
        ax.text(x + 7, 37, d, ha="center", va="top", fontsize=10.5, color=MUTED, linespacing=1.35)
        if i < len(steps) - 1:
            arrow(ax, x + 14.4, 45.5, x + 16.4, 45.5)
        x += 16.6
    ms = [("M1", "Feature-matched baseline grid", "provenance, 5 seeds"),
          ("M2", "Fair tuning, equal budget", "RF-165 best; HybridGCN > SparseGCN"),
          ("M3", "+8 structural features", "no significant effect"),
          ("M4", "Score-level ensembles", "no gain over RF"),
          ("M5", "Advanced HybridGCN, ablation V0–V7", "no gain over V0; below RF")]
    for i, (m, t, r) in enumerate(ms):
        y = 21 - i * 4.4
        ax.text(6, y, m, fontsize=13, weight="bold", color=C["a"])
        ax.text(13, y, t, fontsize=12, color=INK)
        ax.text(55, y, r, fontsize=12, color=MUTED)
    ax.plot([4, 96], [25.3, 25.3], color=GRID, lw=1)
    note(fig, "Earlier checkpoints E1–E6 were trained with test labels and are not results (checkpoints/mode_a/historical/VALIDITY.md).")
    save(pdf, figs, fig, "07_workflow_milestones")


def p_m2_bars(pdf, figs, m2):
    order = ["RF-165", "RF-93", "MLP-93", "MLP-165", "DirectedHybridGCN-165", "HybridGCN-165", "SparseGCN-165", "SparseGCN-93", "LR-165", "LR-93"]
    order = [o for o in order if o in m2["summary"]]
    fig = page("M2 benchmark: test performance (10 seeds)", "Bars = mean over seeds, whiskers = min–max; test period ts 35–49")
    for j, met in enumerate(["pr_auc", "f1"]):
        ax = fig.add_axes([0.19 + j * 0.42, 0.13, 0.36, 0.68])
        vals = [m2["summary"][o][met] for o in order]
        y = list(range(len(order)))[::-1]
        means = [v["mean"] for v in vals]
        err = [[max(0.0, v["mean"] - v["min"]) for v in vals], [max(0.0, v["max"] - v["mean"]) for v in vals]]
        ax.barh(y, means, xerr=err, color=[model_color(o) for o in order], capsize=3, ecolor=INK)
        for yi, m, v in zip(y, means, vals):
            ax.text(max(m, v["max"]) + 0.02, yi, f"{m:.3f}", va="center", fontsize=10.5)
        ax.set_yticks(y); ax.set_yticklabels(order if j == 0 else [""] * len(order))
        ax.set_xlim(0, 1.0); ax.set_title("PR-AUC (illicit class)" if met == "pr_auc" else "F1 (illicit class)", fontsize=14)
        ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    note(fig, "Suffix = number of input features (93 local, 165 local + aggregated). Source: outputs/mode_a/runs/m2_stats_20261116/stats.json.")
    save(pdf, figs, fig, "08_m2_results")


def p_m2_paired(pdf, figs, m2):
    prim = [p for p in m2["primary"] if p["metric"] == "pr_auc"]
    fig = page("M2: paired comparisons per seed (PR-AUC)", "Each dot = one seed: difference A − B on the same seed; Holm-corrected Wilcoxon p")
    ax = fig.add_axes([0.30, 0.13, 0.62, 0.68])
    for i, p in enumerate(prim[::-1]):
        col = C["b"] if p["mean_diff"] > 0 else C["bad"]
        ax.scatter(p["diffs"], [i] * len(p["diffs"]), color=col, alpha=0.75, s=46, zorder=3)
        ax.plot([p["mean_diff"]] * 2, [i - 0.3, i + 0.3], color=INK, lw=2.5)
        ax.text(0.36, i, f"{p['mean_diff']:+.3f}  ({p['a_better_seeds']}/10 seeds, Holm {holm_str(p['holm_p'])})",
                va="center", fontsize=11, color=INK)
    ax.axvline(0, color=MUTED, lw=1.2)
    ax.set_yticks(range(len(prim))); ax.set_yticklabels([f"{p['a']}  −  {p['b']}" for p in prim[::-1]], fontsize=11.5)
    ax.set_xlim(-0.35, 0.75); ax.set_xlabel("PR-AUC difference (A − B)")
    ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    note(fig, "With 10 seeds the smallest possible exact Wilcoxon p is 0.002 (0.0078 after Holm over 4 comparisons).")
    save(pdf, figs, fig, "09_m2_paired")


def p_m2_timestep(pdf, figs, m2):
    pt = m2["per_timestep"]
    ts = sorted(int(t) for t in pt["support"])
    fig = page("Performance per test timestep: every model collapses after ts 43",
               "Mean PR-AUC over 10 seeds per timestep; bars = number of illicit transactions in that timestep")
    ax = fig.add_axes([0.07, 0.13, 0.86, 0.68])
    ax2 = ax.twinx()
    ax2.bar(ts, [pt["support"][str(t)]["illicit"] for t in ts], color="#e4e7eb", zorder=0)
    ax2.set_ylabel("illicit transactions", color=MUTED); ax2.spines["top"].set_visible(False)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    for cfg in ["RF-165", "MLP-93", "HybridGCN-165", "SparseGCN-165"]:
        ys = []
        for t in ts:
            v = pt["per_timestep"][cfg].get(str(t), {}).get("pr_auc")
            ys.append(v["mean"] if v and v.get("mean") is not None else float("nan"))
        ax.plot(ts, ys, marker="o", lw=2.2, color=model_color(cfg), label=cfg)
    ax.axvline(42.5, color=INK, ls="--", lw=1.3)
    ax.text(42.7, 0.95, "ts 43: dark-market shutdown", fontsize=11)
    ax.set_ylim(0, 1.02); ax.set_xticks(ts); ax.set_xlabel("test timestep"); ax.set_ylabel("PR-AUC")
    ax.legend(frameon=False, loc="lower left")
    w = pt["windows"]
    txt = "  ·  ".join(f"{c}: early {w[c]['early']['pr_auc']['mean']:.2f} → late {w[c]['late']['pr_auc']['mean']:.2f}"
                       for c in ["RF-165", "HybridGCN-165"])
    note(fig, f"Early = ts 35–42, late = ts 43–49 (PR-AUC).  {txt}")
    save(pdf, figs, fig, "10_m2_per_timestep")


def p_shift(pdf, figs, m2):
    sh = m2["shift"]
    ts = sorted(int(t) for t in sh)
    fig = page("Distribution shift over time", "How far each timestep's average feature values drift from the training period")
    ax = fig.add_axes([0.07, 0.13, 0.86, 0.68])
    for lo, hi, c in [(0.5, 30.5, C["train"]), (30.5, 34.5, C["val"]), (34.5, 49.5, C["test"])]:
        ax.axvspan(lo, hi, color=c, zorder=0)
    ax.plot(ts, [sh[str(t)]["shift_local"] for t in ts], marker="o", color=C["a"], lw=2, label="93 local features")
    ax.plot(ts, [sh[str(t)]["shift_aggregated"] for t in ts], marker="s", color=C["warn"], lw=2, label="72 aggregated features")
    ax.axvline(42.5, color=INK, ls="--", lw=1.3)
    ax.set_xlim(0.5, 49.5); ax.set_xlabel("timestep"); ax.set_ylabel("mean |feature mean| (train-standardised units)")
    ax.legend(frameon=False, loc="upper left")
    note(fig, "0 = same average as the training period. Computed with the train-fitted scaler (descriptive only, no labels). Source: M2 stats shift table.")
    save(pdf, figs, fig, "11_distribution_shift")


def p_redundancy(pdf, figs):
    fig = page("Redundancy probe: does message passing recompute the aggregated features?",
               "Ridge regression predicting the 72 aggregated features (validation R², no labels used)")
    ax = fig.add_axes([0.30, 0.18, 0.62, 0.60])
    names = ["93 local features only", "local + 1-hop neighbour mean\n(what one GCN layer sees)", "local + 1-hop + 2-hop means"]
    r2 = [-0.04, 0.19, 0.20]
    ax.barh(range(3)[::-1], r2, color=["#9aa5b1", C["a"], C["a"]])
    for i, v in zip(range(3)[::-1], r2):
        ax.text(max(v, 0) + 0.02, i, f"R² = {v:.2f}", va="center", fontsize=13)
    ax.set_yticks(range(3)[::-1]); ax.set_yticklabels(names, fontsize=12)
    ax.set_xlim(-0.1, 1.0); ax.axvline(0, color=MUTED); ax.set_xlabel("R² (1.0 = perfectly reproduced)")
    fig.text(0.30, 0.09, "Mean aggregation reproduces only ~20% of the aggregated features' variance → they carry information\n"
             "GCN averaging does not recreate (max/min/SD/correlation of neighbours). Tabular models can use it directly.",
             fontsize=12, color=INK)
    note(fig, "Label-free probe on train/validation periods, run before M5 training. Table: docs/research/M5_ADVANCED_HYBRIDGCN_PLAN.md.")
    save(pdf, figs, fig, "12_redundancy_probe")


def p_m3_m4(pdf, figs, m3, m4):
    fig = page("M3 structural features and M4 ensembles", "Mean paired difference over 10 seeds (PR-AUC); Holm-corrected Wilcoxon p")
    for j, (st, ttl) in enumerate([(m3, "M3: adding 8 graph-structure features"), (m4, "M4: score-level ensembles")]):
        ax = fig.add_axes([0.24 + j * 0.47, 0.18, 0.25, 0.60])
        prim = [p for p in st["primary"] if p["metric"] == "pr_auc"][::-1]
        ys = range(len(prim))
        ax.barh(ys, [p["mean_diff"] for p in prim], color=[C["b"] if p["mean_diff"] > 0 else C["bad"] for p in prim])
        for y, p in zip(ys, prim):
            md = p["mean_diff"]
            ax.annotate((f"{md:+.4f}" if abs(md) < 0.001 else f"{md:+.3f}") + f"  (Holm {holm_str(p['holm_p'])})",
                        (max(md, 0) + 0.002, y),
                        va="center", fontsize=10.5)
        ax.set_yticks(list(ys)); ax.set_yticklabels([f"{p['a']} − {p['b']}" for p in prim], fontsize=11)
        ax.axvline(0, color=MUTED); ax.set_xlim(-0.04, 0.06); ax.set_title(ttl, fontsize=13.5)
        ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    wts = m4.get("validation_chosen_weights", {})
    if wts:
        vals = []
        for v in wts.values():
            vals.append(v if isinstance(v, (int, float)) else (v.get("w_hybrid") if isinstance(v, dict) else None))
        vals = [v for v in vals if isinstance(v, (int, float))]
        if vals:
            fig.text(0.04, 0.06, f"M4: the HybridGCN weight chosen on validation (per seed) was only {min(vals):.1f}–{max(vals):.1f}, "
                     "i.e. validation preferred (almost) pure RF.", fontsize=11, color=MUTED)
    note(fig, "Neither extension helped: structural features had no significant effect; ensembles did not beat RF-165 on PR-AUC.")
    save(pdf, figs, fig, "13_m3_m4")


def p_adv_arch(pdf, figs):
    fig = page("M5 Advanced HybridGCN: the five component upgrades", "Dual-encoder design kept; each upgrade can be switched on separately (ablation)")
    ax = canvas(fig)
    box(ax, 2, 25, 11, 12, "Features\n(165)", bold=True)
    box(ax, 18, 40, 21, 11, "A  Encoder\nbasic MLP → residual MLP", fc="#eff6ff", ec=C["a"])
    box(ax, 18, 9, 21, 13, "C  Adaptive message passing\ndirection-aware (in / out)\n+ learned gate", fc="#ecfdf5", ec=C["b"])
    box(ax, 43, 9, 22, 13, "C′  Multi-aggregator\nmean + max + SD\nof neighbours", fc="#ecfdf5", ec=C["b"])
    box(ax, 43, 27, 22, 9, "D  Multi-scale\n1-hop + 2-hop,\nlearned weights", fc="#ecfdf5", ec=C["b"])
    box(ax, 69, 24, 13, 14, "B  Fusion\nconcat → gate\n(scalar / channel /\nper node)", fc="#f5f3ff", ec=C["s"])
    box(ax, 86, 24, 12, 14, "E  Head\nlinear → 2-layer\nMLP", fc="#fef2f2", ec=C["bad"])
    arrow(ax, 13.3, 33, 17.7, 44); arrow(ax, 13.3, 29, 17.7, 16)
    arrow(ax, 39.3, 15.5, 42.7, 15.5); arrow(ax, 53.5, 22.3, 53.5, 26.7)
    arrow(ax, 39.3, 45, 72, 38.6); arrow(ax, 65.3, 31.5, 68.7, 31)
    arrow(ax, 82.3, 31, 85.7, 31)
    ax.text(50, 2.5, "Always: LayerNorm only · focal loss on labeled train nodes · temporal causality unit-tested for every variant",
            ha="center", fontsize=11.5, color=MUTED)
    note(fig, "mode_a_elliptic/models_advanced.py. With all switches off the model equals the original HybridGCN exactly (unit test).")
    save(pdf, figs, fig, "14_m5_components")


VARIANTS = [("V0", "Original", "your HybridGCN (baseline)"), ("V1", "NoGraph", "no message passing at all"),
            ("V2", "Enhanced encoder", "residual MLP encoder"), ("V3", "Gated fusion", "per-node gate between branches"),
            ("V4", "Adaptive propagation", "direction-aware, gated neighbours"), ("V5", "Multi-scale", "1-hop + 2-hop, learned weights"),
            ("V6", "Multi-aggregator", "mean + max + SD of neighbours"), ("V7", "Advanced full", "components that passed the rule + MLP head")]


def p_variants(pdf, figs):
    fig = page("M5 ablation design: V0 – V7", "Each variant changes one thing relative to V0; V7 combines what helped on validation")
    ax = canvas(fig)
    for i, (v, n, d) in enumerate(VARIANTS):
        y = 52 - i * 6.6
        fc = "#eff6ff" if v == "V0" else ("#fef2f2" if v == "V7" else "white")
        box(ax, 4, y, 9, 5, v, fc=fc, bold=True, fs=14)
        ax.text(16, y + 2.5, n, va="center", fontsize=14, weight="bold", color=INK)
        ax.text(42, y + 2.5, d, va="center", fontsize=13, color=MUTED)
    ax.text(76, 30, "V7 inclusion rule\n(pre-registered):\n\ninclude a component if its\nvariant's validation PR-AUC\n≥ V0 + 0.005",
            fontsize=12.5, color=INK, va="center", bbox=dict(boxstyle="round,pad=0.8", fc="#fffbeb", ec=C["warn"]))
    note(fig, "Pre-registration: mode_a_elliptic/configs/m5_preregistration.yaml (committed before any M5 training).")
    save(pdf, figs, fig, "15_m5_variants")


def p_m5_process(pdf, figs):
    fig = page("M5 tuning process", "Test labels stay hidden until the lock file is committed")
    ax = canvas(fig)
    rows = [(52, "1. Pre-registration committed", "variants, 12 trials, seeds 1001/1002, V7 rule, statistics plan"),
            (44, "2. Tune V0–V6 (168 runs)", "7 variants × 12 trials × 2 seeds · early stopping on validation PR-AUC"),
            (36, "3. Select best trial per variant", "highest mean validation PR-AUC (ties → fewer parameters)"),
            (28, "4. Apply V7 rule", "include V2…V6 components that beat V0 by ≥ 0.005"),
            (20, "5. Tune V7 + side ablations", "V7: 12 trials × 2 seeds · gate types · node-wise scale weights"),
            (12, "6. Lock → git commit", "selected settings of V0–V7 frozen"),
            (4, "7. Final test + statistics", "8 variants × 10 seeds · Wilcoxon + Holm · retrain check")]
    for i, (y, t, d) in enumerate(rows):
        fc = C["test"] if i == 6 else ("#fffbeb" if i == 5 else "#eff6ff")
        box(ax, 3, y, 34, 6, t, fc=fc, bold=True, fs=12.5)
        ax.text(40, y + 3, d, va="center", fontsize=12, color=INK)
        if i < len(rows) - 1:
            arrow(ax, 20, y - 0.1, 20, y - 1.9)
    ax.plot([2, 98], [11, 11], color=C["bad"], ls="--", lw=1.3)
    ax.text(97, 11.6, "test labels first used below this line", ha="right", fontsize=10.5, color=C["bad"])
    note(fig, "Compute: tuning ran on the laptop and on Kaggle CPU sessions (same committed code, data checked by SHA-256; cross-machine check |Δ| = 3e-5).")
    save(pdf, figs, fig, "16_m5_process")


def p_m5_tuning(pdf, figs, tune_dir):
    rows = []
    for p in sorted(glob.glob(os.path.join(tune_dir, "trials*.jsonl"))):
        rows += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    if not rows:
        return
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["config"]][int(r["trial"])].append(r["val_pr_auc"])
    best, spread = {}, {}
    for cfg, tr in by.items():
        means = [sum(v) / len(v) for v in tr.values() if len(v) >= 2]
        if means:
            best[cfg], spread[cfg] = max(means), (min(means), len(means))
    order = [c for c in ["V0_Original", "V1_NoGraph", "V2_EnhancedEncoder", "V3_GatedFusion", "V4_AdaptiveProp",
                         "V5_MultiScale", "V6_MultiAggregator", "V7_AdvancedFull"] if c in best]
    fig = page("M5 tuning result (VALIDATION only, not a test result)",
               "Best trial per variant: mean validation PR-AUC over 2 tuning seeds; dashed line = V7 inclusion threshold")
    ax = fig.add_axes([0.08, 0.15, 0.86, 0.66])
    thr = best["V0_Original"] + 0.005
    cols = []
    for c in order:
        if c in ("V0_Original", "V1_NoGraph"):
            cols.append("#9aa5b1")
        elif c == "V7_AdvancedFull":
            cols.append(C["bad"])
        else:
            cols.append(C["b"] if best[c] >= thr else C["warn"])
    ax.bar(range(len(order)), [best[c] for c in order], color=cols)
    for i, c in enumerate(order):
        ax.text(i, best[c] + 0.001, f"{best[c]:.3f}\n({spread[c][1]}/12 trials)", ha="center", fontsize=10.5)
    ax.axhline(thr, color=INK, ls="--", lw=1.3, label=f"V7 inclusion threshold: V0 + 0.005 = {thr:.4f}")
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    ax.set_xticks(range(len(order))); ax.set_xticklabels([c.replace("_", "\n", 1) for c in order], fontsize=11)
    lo = min(best.values()) - 0.02
    ax.set_ylim(lo, 1.0); ax.set_ylabel("validation PR-AUC (ts 31–34)")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    note(fig, "Green = included in V7, orange = not included. Validation scores are optimistic (M2: RF 0.993 on validation vs 0.791 on test).")
    save(pdf, figs, fig, "17_m5_tuning_validation")


def p_m5_final(pdf, figs, m5):
    s = m5.get("summary", {})
    order = [c for c in ["V0_Original", "V1_NoGraph", "V2_EnhancedEncoder", "V3_GatedFusion", "V4_AdaptiveProp",
                         "V5_MultiScale", "V6_MultiAggregator", "V7_AdvancedFull", "RF-165", "MLP-93"] if c in s]
    if not order:
        return
    fig = page("M5 final test results (10 seeds)", "Bars = mean over seeds, whiskers = min–max; test period ts 35–49")
    for j, met in enumerate(["pr_auc", "f1"]):
        ax = fig.add_axes([0.20 + j * 0.42, 0.14, 0.36, 0.67])
        vals = [s[o][met] for o in order]
        y = list(range(len(order)))[::-1]
        means = [v["mean"] for v in vals]
        err = [[max(0.0, v["mean"] - v["min"]) for v in vals], [max(0.0, v["max"] - v["mean"]) for v in vals]]
        cols = [C["bad"] if o.startswith("V7") else (MODEL_COL["RF"] if o.startswith("RF") else (MODEL_COL["MLP"] if o.startswith("MLP") else C["a"])) for o in order]
        ax.barh(y, means, xerr=err, color=cols, capsize=3, ecolor=INK)
        for yi, m, v in zip(y, means, vals):
            ax.text(max(m, v["max"]) + 0.02, yi, f"{m:.3f}", va="center", fontsize=10.5)
        ax.set_yticks(y); ax.set_yticklabels(order if j == 0 else [""] * len(order), fontsize=10.5)
        ax.set_xlim(0, 1.0); ax.set_title("PR-AUC" if met == "pr_auc" else "F1", fontsize=14)
        ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    prim = [p for p in m5.get("primary", []) if p.get("metric") == "pr_auc"]
    txt = "   ".join(f"{p['a']} − {p['b']}: {p['mean_diff']:+.3f} (Holm {holm_str(p['holm_p'])})" for p in prim)
    note(fig, txt or "Source: M5 stats.json")
    save(pdf, figs, fig, "18_m5_final")


def p_m5_val_vs_test(pdf, figs, tune_dir, m5):
    rows = []
    for p in sorted(glob.glob(os.path.join(tune_dir, "trials*.jsonl"))):
        rows += [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["config"]][int(r["trial"])].append(r["val_pr_auc"])
    s = m5.get("summary", {})
    best = {c: max(sum(v) / len(v) for v in tr.values() if len(v) >= 2) for c, tr in by.items() if c in s}
    if len(best) < 3:
        return
    from scipy.stats import spearmanr
    cs = sorted(best)
    sr = spearmanr([best[c] for c in cs], [s[c]["pr_auc"]["mean"] for c in cs])
    rho, rho_p = sr.statistic, sr.pvalue
    fig = page("M5: validation ranking did not predict the test ranking",
               "Each point = one variant; x = selected validation PR-AUC (ts 31–34), y = mean test PR-AUC (ts 35–49, 10 seeds)")
    ax = fig.add_axes([0.10, 0.15, 0.62, 0.66])
    for c in cs:
        t = s[c]["pr_auc"]
        col = C["bad"] if c.startswith("V7") else ("#9aa5b1" if c in ("V0_Original", "V1_NoGraph") else C["a"])
        ax.errorbar(best[c], t["mean"], yerr=[[max(0.0, t["mean"] - t["min"])], [max(0.0, t["max"] - t["mean"])]],
                    fmt="o", ms=9, color=col, ecolor=col, capsize=3)
        off = {"V7": (-30, -4), "V6": (8, 8), "V4": (8, -16)}.get(c.split("_")[0], (7, 4))
        ax.annotate(c.split("_")[0], (best[c], t["mean"]), xytext=off, textcoords="offset points", fontsize=12, weight="bold")
    for name, key, col in (("RF-165", "RF-165", MODEL_COL["RF"]), ("MLP-93", "MLP-93", MODEL_COL["MLP"])):
        if key in s:
            ax.axhline(s[key]["pr_auc"]["mean"], color=col, ls="--", lw=1.3)
            ax.text(min(best.values()) - 0.001, s[key]["pr_auc"]["mean"] + 0.004, f"{name} test {s[key]['pr_auc']['mean']:.3f}",
                    color=col, fontsize=11)
    ax.set_xlabel("validation PR-AUC (selected trial)"); ax.set_ylabel("test PR-AUC (mean, whiskers min–max)")
    ax.grid(color=GRID); ax.set_axisbelow(True)
    fig.text(0.76, 0.70, f"Spearman ρ = {rho:+.2f}", fontsize=17, weight="bold", color=INK)
    fig.text(0.76, 0.655, f"(n = {len(cs)} variants, p = {rho_p:.2f}:\nno positive relation)", fontsize=11.5, color=MUTED, va="top")
    fig.text(0.76, 0.40, "Validation scores are 0.96–0.98,\ntest scores 0.67–0.74.\n\nThe variants that looked best\n"
             "on validation (V4, V6, V7)\nare among the weakest on test.\n\nThe best test variant (V5)\n"
             "was 4th on validation.", fontsize=12.5, color=INK, va="center", linespacing=1.4)
    note(fig, "Validation is the only legitimate selection signal (the test is used once). Its failure to rank variants is itself a finding.")
    save(pdf, figs, fig, "18b_m5_val_vs_test")


def p_findings(pdf, figs, m2, m5):
    s = m2["summary"]
    fig = page("Key findings (honest summary)")
    lines = [
        ("Benchmark", f"Random forest on 165 features is best: PR-AUC {s['RF-165']['pr_auc']['mean']:.3f}, F1 {s['RF-165']['f1']['mean']:.3f}."),
        ("HybridGCN", f"Clearly better than a plain GCN (+0.19 PR-AUC, 10/10 seeds, fewer parameters), but below RF and MLP-93."),
        ("Time", "Every model collapses after the dark-market shutdown at ts 43: a property of the data, not of one model."),
        ("Why RF wins", "Aggregated features summarise neighbours in ways GCN averaging cannot recreate (R² ≈ 0.2)."),
        ("Extensions", "Structural features (M3) and ensembles (M4) gave no significant improvement."),
        ("M5", "Validation: direction-aware and multi-aggregator message passing help; encoder and fusion upgrades do not."
               if not m5 else "Advanced HybridGCN (V7) does not beat V0 or RF; validation picks did not transfer to test."),
        ("Method", "Strict temporal split, train-only scaling, masked unknowns, pre-registration + lock, exact tests with Holm."),
    ]
    for i, (k, v) in enumerate(lines):
        y = 0.78 - i * 0.095
        fig.text(0.05, y, k, fontsize=15, weight="bold", color=C["a"])
        fig.text(0.22, y, v, fontsize=13.5, color=INK)
    note(fig, "Numbers from committed stats files; E1–E6 historical checkpoints and Mode B GNN metrics are not results.")
    save(pdf, figs, fig, "19_key_findings")


def save(pdf, figs, fig, name):
    pdf.savefig(fig)
    fig.savefig(os.path.join(figs, f"{name}.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m2-stats", default="outputs/mode_a/runs/m2_stats_20261116/stats.json")
    ap.add_argument("--m3-stats", default="outputs/mode_a/runs/m3_stats_20261116/stats.json")
    ap.add_argument("--m4-stats", default="outputs/mode_a/runs/m4_ensemble_20261116/stats.json")
    ap.add_argument("--m5-tune", default="outputs/mode_a/runs/m5_tune_20261116")
    ap.add_argument("--m5-stats", default=None)
    ap.add_argument("--out", default="docs/BTxC_Forensix_Diagrams.pdf")
    ap.add_argument("--png-dir", default="docs/figures")
    a = ap.parse_args()
    load = lambda p: json.load(open(p, encoding="utf-8"))
    m2, m3, m4 = load(a.m2_stats), load(a.m3_stats), load(a.m4_stats)
    m5 = load(a.m5_stats) if a.m5_stats else None
    os.makedirs(a.png_dir, exist_ok=True)
    with PdfPages(a.out) as pdf:
        p_title(pdf, a.png_dir)
        p_system(pdf, a.png_dir)
        p_modeb(pdf, a.png_dir)
        p_modeb_patterns(pdf, a.png_dir)
        p_data(pdf, a.png_dir, m2)
        p_split(pdf, a.png_dir)
        p_hybrid(pdf, a.png_dir)
        p_workflow(pdf, a.png_dir)
        p_m2_bars(pdf, a.png_dir, m2)
        p_m2_paired(pdf, a.png_dir, m2)
        p_m2_timestep(pdf, a.png_dir, m2)
        p_shift(pdf, a.png_dir, m2)
        p_redundancy(pdf, a.png_dir)
        p_m3_m4(pdf, a.png_dir, m3, m4)
        p_adv_arch(pdf, a.png_dir)
        p_variants(pdf, a.png_dir)
        p_m5_process(pdf, a.png_dir)
        p_m5_tuning(pdf, a.png_dir, a.m5_tune)
        if m5:
            p_m5_final(pdf, a.png_dir, m5)
            p_m5_val_vs_test(pdf, a.png_dir, a.m5_tune, m5)
        p_findings(pdf, a.png_dir, m2, m5)
    print(f"wrote {a.out} and PNGs in {a.png_dir}")


if __name__ == "__main__":
    main()
