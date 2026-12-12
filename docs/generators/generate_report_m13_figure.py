"""
docs/generators/generate_report_m13_figure.py
---------------------------------------------
Figure 4 of the project report: pooled test PR-AUC by label delay for the M13 rolling refit
and variant B (M13b), against the fixed M11 model. Every number is read from the saved stats.

Usage:
  python docs/generators/generate_report_m13_figure.py \
      --m13 outputs/mode_a/runs/m13_stats_20261211/stats.json \
      --m13b outputs/mode_a/runs/m13b_stats_20261211/stats.json \
      --out docs/figures/20_m13_label_delay.png
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, GREY, INK, MUTED = "#2a7bd5", "#9a9a8c", "#1f1f1f", "#6b6b6b"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--m13", required=True)
    p.add_argument("--m13b", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    m13 = json.load(open(a.m13, encoding="utf-8"))["summary"]
    m13b = json.load(open(a.m13b, encoding="utf-8"))["summary"]
    std = {int(c[9:]): v["all"]["pr_auc"]["mean"] for c, v in m13.items() if c.startswith("ROLL-TN-d") and c[9:].isdigit()}
    full = {int(c[9:].split("-")[0]): v["all"]["pr_auc"]["mean"] for c, v in m13b.items()
            if c.startswith("ROLL-TN-d") and c.endswith("-Full")}
    fixed = m13b["FIX-TN"]["all"]["pr_auc"]["mean"]

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=160)
    ks = sorted(full)
    ax.plot(ks, [full[k] for k in ks], color=BLUE, lw=2.4, marker="o", ms=7, zorder=3)
    ks2 = sorted(std)
    ax.plot(ks2, [std[k] for k in ks2], color=GREY, lw=2.0, marker="o", ms=6, zorder=2)
    ax.axhline(fixed, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    for k in ks:
        ax.annotate(f"{full[k]:.3f}", (k, full[k]), textcoords="offset points", xytext=(0, 9), ha="center",
                    fontsize=10.5, color=BLUE, fontweight="bold" if k == 1 else "normal")
    for k in (1, 4, 8):
        ax.annotate(f"{std[k]:.3f}", (k, std[k]), textcoords="offset points", xytext=(0, -17), ha="center",
                    fontsize=10, color=MUTED)
    ax.text(8.2, full[8] + 0.024, "variant B: refit on\nall labels up to t - d", color=BLUE, fontsize=10.5, va="center")
    ax.text(8.15, std[8], "standard refit", color=MUTED, fontsize=10.5, va="center")
    ax.text(8.15, fixed - 0.014, f"fixed M11 model\n(no retraining) {fixed:.3f}", color=MUTED, fontsize=10, va="center")
    ax.set_xlim(0.6, 8.4)
    ax.set_ylim(0.64, 0.88)
    ax.set_xticks(range(1, 9))
    ax.set_xlabel("label delay d (timesteps, about two weeks each)", fontsize=10.5, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c8")
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    fig.text(0.03, 0.95, "Retraining helps only while labels are fresh", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.03, 0.905, "Pooled test PR-AUC (ts 35-49), mean of 10 seeds; second protocol (M13, M13b)",
             fontsize=10.5, color=MUTED)
    fig.subplots_adjust(left=0.08, right=0.76, top=0.84, bottom=0.12)
    fig.savefig(a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
