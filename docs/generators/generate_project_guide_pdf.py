"""
docs/generators/generate_project_guide_pdf.py
---------------------------------------------
Builds docs/BTxC_Forensix_Project_Guide.pdf: one document that explains the whole project
(goal, data, pipeline, models, leakage protection, M1/M2 experiments, results, explainability,
Mode B, limitations, how to run, likely viva questions).

Every result number is read from saved artifacts at build time (nothing is typed in by hand):
  --stats   outputs/mode_a/runs/<m2_stats run>/stats.json
  --tune    outputs/mode_a/runs/m2_tune_20261115/selected_configs.json
  --m1      outputs/mode_a/runs/m1_baseline_20261115/summary.json
  --repro   optional JSON written by `m2-reproduce reload` (reproducibility verdict)
  --cases   optional JSON with explainability case summaries

Usage:
  python docs/generators/generate_project_guide_pdf.py --stats outputs/mode_a/runs/m2_stats_X/stats.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.legends import Legend
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

# ── Style ────────────────────────────────────────────────────────────────────
INK = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#52606d")
ACCENT = colors.HexColor("#2563eb")
ACCENT_LIGHT = colors.HexColor("#dbeafe")
WARN_BG = colors.HexColor("#fef3c7")
OK_BG = colors.HexColor("#dcfce7")
GRID = colors.HexColor("#cbd2d9")
SERIES = [colors.HexColor(c) for c in ("#2563eb", "#d97706", "#059669", "#dc2626", "#7c3aed", "#0891b2")]

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=18, textColor=INK, spaceBefore=6, spaceAfter=10)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=13.5, textColor=ACCENT, spaceBefore=10, spaceAfter=6)
H3 = ParagraphStyle("H3", parent=ss["Heading3"], fontSize=11, textColor=INK, spaceBefore=6, spaceAfter=3)
BODY = ParagraphStyle("Body", parent=ss["BodyText"], fontSize=10, leading=14, textColor=INK, spaceAfter=6)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=8.5, leading=11, textColor=MUTED)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.3, leading=10.2, spaceAfter=0)
CELLB = ParagraphStyle("CellB", parent=CELL, fontName="Helvetica-Bold")
BULLET = ParagraphStyle("Bullet", parent=BODY, leftIndent=14, bulletIndent=4, spaceAfter=3)
TITLE = ParagraphStyle("Title", parent=ss["Title"], fontSize=26, leading=32, textColor=INK, alignment=TA_CENTER)
SUB = ParagraphStyle("Sub", parent=BODY, fontSize=12, leading=16, alignment=TA_CENTER, textColor=MUTED)


def P(t: str, s: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(t, s)


def bullets(items: List[str]) -> List[Paragraph]:
    return [Paragraph(i, BULLET, bulletText="•") for i in items]


def box(text: str, bg=ACCENT_LIGHT, title: Optional[str] = None) -> Table:
    content = [P(f"<b>{title}</b>", CELLB)] if title else []
    content.append(P(text, ParagraphStyle("BoxBody", parent=BODY, spaceAfter=0)))
    t = Table([[content]], colWidths=[16.4 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 0.5, GRID),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return t


def table(rows: List[List[Any]], widths: Optional[List[float]] = None, bold_rows: Optional[List[int]] = None,
          shade_rows: Optional[List[int]] = None) -> Table:
    bold_rows = bold_rows or []
    data = [[P(str(c), CELLB if (r == 0 or r in bold_rows) else CELL) for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), ACCENT_LIGHT), ("GRID", (0, 0), (-1, -1), 0.4, GRID),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 4),
          ("RIGHTPADDING", (0, 0), (-1, -1), 4), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    for r in shade_rows or []:
        st.append(("BACKGROUND", (0, r), (-1, r), OK_BG))
    t.setStyle(TableStyle(st))
    return t


def fmt(d: Optional[Dict[str, Any]], k: int = 3) -> str:
    if not d or d.get("mean") is None:
        return "n/a"
    return f"{d['mean']:.{k}f} ± {d['std_sample']:.{k}f}"


# ── Diagrams ─────────────────────────────────────────────────────────────────

def _arrow(d: Drawing, x1, y1, x2, y2, col=MUTED):
    d.add(Line(x1, y1, x2, y2, strokeColor=col, strokeWidth=1.2))
    import math
    a = math.atan2(y2 - y1, x2 - x1)
    s = 5
    d.add(Polygon([x2, y2, x2 - s * math.cos(a - 0.4), y2 - s * math.sin(a - 0.4),
                   x2 - s * math.cos(a + 0.4), y2 - s * math.sin(a + 0.4)], fillColor=col, strokeColor=col))


def _node(d: Drawing, x, y, w, h, lines: List[str], fill=ACCENT_LIGHT, stroke=ACCENT):
    d.add(Rect(x, y, w, h, rx=4, ry=4, fillColor=fill, strokeColor=stroke, strokeWidth=0.8))
    n = len(lines)
    for i, ln in enumerate(lines):
        yy = y + h / 2 + (n - 1) * 5.5 - i * 11 - 3
        d.add(String(x + w / 2, yy, ln, fontName="Helvetica-Bold" if i == 0 else "Helvetica",
                     fontSize=8 if i == 0 else 7, fillColor=INK, textAnchor="middle"))


def pipeline_diagram() -> Drawing:
    d = Drawing(470, 245)
    w, h = 132, 42
    rows = [
        [(["Elliptic CSVs", "features, classes, edges"]), (["Temporal split", "train 1-30 | val 31-34 | test 35-49"]),
         (["Scaler", "fit on train nodes only"])],
        [(["Train model", "loss on labeled train nodes"]), (["Early stop + tuning", "validation PR-AUC only"]),
         (["Threshold", "max F1 on validation"])],
        [(["Test once", "fixed threshold, ts 35-49"]), (["Statistics", "Wilcoxon + Holm, bootstrap"]),
         (["Report", "per-timestep, explainability"])],
    ]
    xs = [5, 169, 333]
    ys = [195, 110, 25]
    fills = [ACCENT_LIGHT, ACCENT_LIGHT, OK_BG]
    for r, row in enumerate(rows):
        for c, lines in enumerate(row):
            _node(d, xs[c], ys[r], w, h, lines, fill=fills[r])
            if c < 2:
                _arrow(d, xs[c] + w, ys[r] + h / 2, xs[c + 1], ys[r] + h / 2)
        if r < 2:
            _arrow(d, xs[2] + w / 2, ys[r], xs[0] + w / 2, ys[r + 1] + h)
    d.add(String(235, 6, "test labels are hidden until the configurations are locked in git",
                 fontName="Helvetica-Oblique", fontSize=7.5, fillColor=colors.HexColor("#b45309"), textAnchor="middle"))
    return d


def hybrid_diagram() -> Drawing:
    d = Drawing(470, 330)
    _node(d, 150, 290, 170, 32, ["Transaction features (165)", "after train-only scaling"])
    _node(d, 40, 225, 160, 38, ["Local encoder", "93 -> h: Linear, LayerNorm, ReLU, Dropout"])
    _node(d, 270, 225, 160, 38, ["Aggregated encoder", "72 -> h: Linear, LayerNorm, ReLU, Dropout"])
    _node(d, 135, 160, 200, 38, ["Fusion", "concat [h_local, h_agg] -> h, + h_local residual"])
    _node(d, 135, 98, 200, 38, ["GCN layer 1", "A_hat . H . W, LayerNorm, ReLU, + residual"])
    _node(d, 135, 38, 200, 38, ["GCN layer 2", "A_hat . H . W, LayerNorm, ReLU, + residual"])
    _node(d, 360, 38, 100, 38, ["Classifier", "Linear -> P(illicit)"], fill=OK_BG)
    _arrow(d, 210, 290, 120, 263)
    _arrow(d, 260, 290, 350, 263)
    _arrow(d, 120, 225, 200, 198)
    _arrow(d, 350, 225, 270, 198)
    _arrow(d, 235, 160, 235, 136)
    _arrow(d, 235, 98, 235, 76)
    _arrow(d, 335, 57, 360, 57)
    d.add(String(10, 117, "A_hat = normalised", fontName="Helvetica", fontSize=7, fillColor=MUTED))
    d.add(String(10, 108, "adjacency with self-loops", fontName="Helvetica", fontSize=7, fillColor=MUTED))
    d.add(String(10, 99, "(Directed variant: separate", fontName="Helvetica", fontSize=7, fillColor=MUTED))
    d.add(String(10, 90, "weights for A_in, A_out, self)", fontName="Helvetica", fontSize=7, fillColor=MUTED))
    return d


def split_diagram() -> Drawing:
    d = Drawing(470, 60)
    total = 49
    scale = 460 / total
    parts = [(1, 30, "Train ts 1-30", ACCENT_LIGHT), (31, 34, "Val 31-34", WARN_BG), (35, 49, "Test ts 35-49", OK_BG)]
    for lo, hi, lab, col in parts:
        x = 5 + (lo - 1) * scale
        w = (hi - lo + 1) * scale
        d.add(Rect(x, 25, w, 26, fillColor=col, strokeColor=GRID))
        d.add(String(x + w / 2, 34, lab, fontName="Helvetica-Bold", fontSize=8, fillColor=INK, textAnchor="middle"))
    x43 = 5 + 42 * scale
    d.add(Line(x43, 18, x43, 56, strokeColor=colors.HexColor("#dc2626"), strokeWidth=1.2, strokeDashArray=[3, 2]))
    d.add(String(x43 + 2, 8, "ts 43: every model stops detecting", fontName="Helvetica", fontSize=7,
                 fillColor=colors.HexColor("#dc2626")))
    d.add(String(5, 8, "time ->", fontName="Helvetica", fontSize=7, fillColor=MUTED))
    return d


def bar_chart(models: List[str], m1: List[Optional[float]], m2: List[Optional[float]]) -> Drawing:
    d = Drawing(470, 230)
    bc = VerticalBarChart()
    bc.x, bc.y, bc.width, bc.height = 40, 60, 410, 150
    bc.data = [[v or 0 for v in m1], [v or 0 for v in m2]]
    bc.valueAxis.valueMin, bc.valueAxis.valueMax, bc.valueAxis.valueStep = 0, 1, 0.2
    bc.valueAxis.labels.fontSize = 7
    bc.categoryAxis.categoryNames = models
    bc.categoryAxis.labels.angle = 35
    bc.categoryAxis.labels.boxAnchor = "ne"
    bc.categoryAxis.labels.fontSize = 6.5
    bc.categoryAxis.labels.fontName = bc.valueAxis.labels.fontName = "Helvetica"
    bc.bars[0].fillColor = colors.HexColor("#94a3b8")
    bc.bars[1].fillColor = ACCENT
    bc.bars.strokeColor = None
    bc.groupSpacing = 6
    d.add(bc)
    lg = Legend()
    lg.x, lg.y = 50, 222
    lg.alignment = "right"
    lg.columnMaximum = 1
    lg.fontSize = 7.5
    lg.fontName = "Helvetica"
    lg.colorNamePairs = [(colors.HexColor("#94a3b8"), "M1 default settings (5 seeds)"), (ACCENT, "M2 tuned (10 seeds)")]
    lg.deltax = 150
    d.add(lg)
    d.add(String(2, 215, "PR-AUC", fontName="Helvetica", fontSize=7.5, fillColor=MUTED))
    return d


def timestep_chart(series: Dict[str, List[float]], ts: List[int]) -> Drawing:
    d = Drawing(470, 230)
    lp = LinePlot()
    lp.x, lp.y, lp.width, lp.height = 40, 35, 410, 160
    names = list(series)
    lp.data = [[(t, v) for t, v in zip(ts, series[n])] for n in names]
    for i in range(len(names)):
        lp.lines[i].strokeColor = SERIES[i % len(SERIES)]
        lp.lines[i].strokeWidth = 1.5
        lp.lines[i].symbol = makeMarker("FilledCircle", size=3, fillColor=SERIES[i % len(SERIES)])
    lp.xValueAxis.valueMin, lp.xValueAxis.valueMax, lp.xValueAxis.valueSteps = ts[0], ts[-1], ts
    lp.yValueAxis.valueMin, lp.yValueAxis.valueMax, lp.yValueAxis.valueStep = 0, 1, 0.2
    lp.xValueAxis.labels.fontSize = lp.yValueAxis.labels.fontSize = 7
    lp.xValueAxis.labels.fontName = lp.yValueAxis.labels.fontName = "Helvetica"
    d.add(lp)
    x43 = 40 + (43 - ts[0]) / (ts[-1] - ts[0]) * 410
    d.add(Line(x43, 35, x43, 195, strokeColor=colors.HexColor("#dc2626"), strokeDashArray=[3, 2]))
    d.add(String(x43 + 3, 185, "ts 43", fontName="Helvetica", fontSize=7, fillColor=colors.HexColor("#dc2626")))
    lg = Legend()
    lg.x, lg.y = 45, 222
    lg.alignment = "right"
    lg.columnMaximum = 1
    lg.deltax = 88
    lg.fontSize = 7
    lg.fontName = "Helvetica"
    lg.colorNamePairs = [(SERIES[i % len(SERIES)], n) for i, n in enumerate(names)]
    d.add(lg)
    d.add(String(240, 10, "test timestep", fontName="Helvetica", fontSize=7.5, fillColor=MUTED, textAnchor="middle"))
    d.add(String(25, 200, "F1", fontName="Helvetica", fontSize=7.5, fillColor=MUTED))
    return d


# ── Build ────────────────────────────────────────────────────────────────────

def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.2 * cm, "BTxC Forensix: project guide")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"page {doc.page}")
    canvas.restoreState()


def build(stats: Dict[str, Any], tune: Dict[str, Any], m1: Dict[str, Any], repro: Optional[Dict[str, Any]],
          cases: Optional[Dict[str, Any]], text: Dict[str, str], out: str,
          m3: Optional[Dict[str, Any]] = None, m3x: Optional[Dict[str, Any]] = None,
          m4: Optional[Dict[str, Any]] = None, m5: Optional[Dict[str, Any]] = None) -> None:
    S = stats["summary"]
    cfgs = list(S)
    seeds = stats["seeds"]
    best_f1 = max(cfgs, key=lambda c: S[c]["f1"]["mean"])
    best_ap = max(cfgs, key=lambda c: S[c]["pr_auc"]["mean"])
    story: List[Any] = []

    # Title
    story += [Spacer(1, 4 * cm), P("BTxC Forensix", TITLE), Spacer(1, 6),
              P("How the whole project works: goal, data, models, experiments, results, and how to run it", SUB),
              Spacer(1, 1.2 * cm),
              box("This guide is written to help you <b>understand and defend</b> the project, for example in a viva. "
                  "It explains <i>what</i> each part does and <i>why</i> it was done that way. Every result number is "
                  f"read from saved run files at build time (M2 final run <b>{stats['final_run_id']}</b>, tuning run "
                  f"<b>{tune.get('tune_run_id')}</b>, frozen M1 run). Claims that the evidence does not support are "
                  "stated as such.", title="How to read this guide"),
              Spacer(1, 0.8 * cm)]
    toc = ["1. The goal in one page", "2. The data (Elliptic)", "3. The pipeline, step by step",
           "4. Leakage protection: why the numbers can be trusted", "5. The models", "6. The experiments: M1 and M2",
           "7. Results", "8. Detection over time: the timestep 43 collapse", "9. Follow-up experiments: M3 features, M4 ensembles, M5 Advanced HybridGCN", "10. Reproducibility",
           "11. Explainability", "12. Mode B: rule-based UTXO forensics", "13. Honest conclusions and limitations",
           "14. Project structure and how to run everything", "15. Likely examiner questions", "16. Glossary"]
    story += [P("<b>Contents</b>", H3)] + [P(t, SMALL) for t in toc] + [PageBreak()]

    # 1 Goal
    story += [P("1. The goal in one page", H1),
              P("Bitcoin is pseudonymous: anyone can see every payment, but not who made it. Criminals use it for "
                "ransomware, scams and dark markets. Investigators therefore want tools that point to <b>suspicious "
                "transactions</b> in the public transaction graph."),
              P("The project has two independent parts, called modes:"),
              table([["Mode", "Question", "Method", "Data"],
                     ["A (main research)", "Can a graph neural network spot illicit transactions better than "
                      "ordinary machine learning, when tested honestly on the future?",
                      "Supervised learning: LR, RF, MLP, GCN, and the proposed HybridGCN", "Elliptic dataset (real, labeled)"],
                     ["B (tool)", "Given raw Bitcoin transactions, which addresses belong together and which "
                      "patterns look like laundering?", "Rule-based heuristics + Union-Find clustering + D3.js "
                      "dashboard", "Raw UTXO CSV (synthetic demo data in this repo)"]],
                    [3.0, 5.6, 4.6, 3.2]),
              Spacer(1, 8),
              box("<b>Research question (Mode A).</b> Does a dual-encoder graph convolutional network (HybridGCN) "
                  "detect illicit Bitcoin transactions better than tabular models and plain GCNs, under a strictly "
                  "chronological protocol where nothing from the future is used?"),
              Spacer(1, 6),
              P("Three things matter, in this order:"),
              *bullets(["<b>Validity:</b> no information from the test period may leak into training or model "
                        "choice. Many published Elliptic results do not guarantee this, so this is the core of the work.",
                        "<b>Fairness:</b> every model gets the same data split, the same features where meaningful, and "
                        "(in M2) the same tuning budget, chosen in advance.",
                        "<b>Detection quality</b> on the rare illicit class, measured by F1 and PR-AUC."]),
              P("The honest headline answer, explained in section 7: " + text["headline"]),
              PageBreak()]

    # 2 Data
    story += [P("2. The data (Elliptic)", H1),
              P("The Elliptic dataset (released by Elliptic and MIT-IBM, 2019) is a graph of real Bitcoin transactions."),
              table([["Item", "Value", "What it means"],
                     ["Nodes", "203,769", "each node is one Bitcoin transaction"],
                     ["Edges", "234,355", "directed payment flow: an output of A is spent by B. All edges connect "
                      "transactions in the same timestep (verified)."],
                     ["Timesteps", "49", "about two weeks each; a timestep is a connected snapshot"],
                     ["Features", "165 = 93 local + 72 aggregated", "local: about the transaction itself (fees, "
                      "inputs, outputs, ...). Aggregated: summaries of its one-hop neighbours. Features are anonymised."],
                     ["Labels", "4,545 illicit / 42,019 licit / 157,205 unknown",
                      "77% of nodes have no label: they stay in the graph but never count in loss or metrics"]],
                    [2.4, 4.4, 9.6]),
              Spacer(1, 8),
              P("<b>Why this is hard.</b> Only about 10% of labeled transactions are illicit, so accuracy is "
                "meaningless (predicting \"licit\" for everything gives about 90%). That is why the project reports F1 "
                "and PR-AUC on the illicit class."),
              P("2.1 The temporal split", H2), split_diagram(),
              table([["Split", "Timesteps", "Nodes", "Labeled (illicit)", "Used for"],
                     ["Train", "1-30", "123,287", "26,905 (2,954)", "fitting the model; fitting the feature scaler"],
                     ["Validation", "31-34", "12,978", "2,989 (508)", "early stopping, tuning, decision threshold"],
                     ["Test", "35-49", "67,504", "16,670 (1,083)", "reported once at the end, never used for a choice"]],
                    [2.2, 2.0, 2.0, 3.0, 7.2]),
              Spacer(1, 6),
              P("<b>Why split by time and not randomly?</b> A real investigator trains on the past and applies the "
                "model to the future. A random split lets the model see transactions from the same weeks as the test "
                "data, which inflates scores. The chronological split simulates real deployment."),
              PageBreak()]

    # 3 Pipeline
    story += [P("3. The pipeline, step by step", H1), pipeline_diagram(), Spacer(1, 6),
              *bullets(["<b>Load</b> the three CSVs and build the graph (sparse adjacency matrix).",
                        "<b>Split</b> by timestep into train / validation / test.",
                        "<b>Scale</b> the features with a StandardScaler fitted on training nodes only.",
                        "<b>Train</b> each model. The loss (focal loss) uses only labeled training nodes. Unknown nodes "
                        "pass messages in the graph but are ignored by the loss (ignore_index = -1).",
                        "<b>Early stopping and tuning</b> look only at validation PR-AUC.",
                        "<b>Threshold:</b> a model outputs a probability. The cut-off that turns it into \"illicit\" is "
                        "the value in [0.05, 0.95] that maximises F1 on validation.",
                        "<b>Test once</b> with that fixed threshold, and compute F1, precision, recall, PR-AUC and ROC-AUC.",
                        "<b>Statistics</b> over 10 seeds, a per-timestep breakdown, and explainability for single cases."]),
              PageBreak()]

    # 4 Leakage
    story += [P("4. Leakage protection: why the numbers can be trusted", H1),
              P("\"Leakage\" means information from the test period reaching the model or the choices made about "
                "it. It is the most common reason published results do not hold up. Each safeguard below exists for "
                "a specific way leakage could happen."),
              table([["Safeguard", "The leak it prevents"],
                     ["Chronological split", "training on transactions from the same weeks as the test set"],
                     ["Scaler fitted on train nodes only", "feature means and SDs computed with future data"],
                     ["LayerNorm instead of BatchNorm", "BatchNorm statistics mix nodes from different periods across "
                      "the whole graph; LayerNorm normalises each node on its own"],
                     ["Loss with ignore_index = -1, test labels masked", "test labels influencing gradients"],
                     ["Graph per period uses only edges up to that period", "future edges at inference (neutral on "
                      "Elliptic because all edges are within one timestep, but correct by construction; bug RB-18 fixed)"],
                     ["Threshold chosen on validation", "picking the cut-off that looks best on test"],
                     ["Pre-registration + lock file in git (M2)", "choosing hyperparameters after seeing test results, "
                      "even unconsciously. The final run refuses to start unless the lock file is committed and unchanged."],
                     ["Leakage test suite", "tests perturb test labels, test features and future edges and check that "
                      "training-period outputs do not change (mode_a_elliptic/tests/test_production_leakage.py)"]],
                    [5.2, 11.2]),
              Spacer(1, 8),
              box("An independent re-computation of the M1 results (docs/research/M1_INDEPENDENT_VERIFICATION_REPORT.md) "
                  "gave the verdict <b>PASS WITH LIMITATIONS</b>. Known open gaps are tracked in docs/RESEARCH_BUG_LOG.md "
                  "(RB-01 to RB-25), for example RB-25: the leakage tests do not yet cover every runner at full settings.",
                  bg=OK_BG),
              PageBreak()]

    # 5 Models
    rows = [["Name", "Uses graph?", "Input", "Idea", "Parameters (M2)"]]
    desc = {"LR": "logistic regression (linear), balanced class weights",
            "RF": "random forest of decision trees, balanced class weights",
            "MLP": "2-layer neural network, LayerNorm; no graph",
            "SparseGCN": "standard 2-layer graph convolutional network",
            "HybridGCN": "proposed: two encoders (local, aggregated) + fusion + 2 GCN layers",
            "DirectedHybridGCN": "HybridGCN with separate weights for incoming / outgoing edges"}
    for c in cfgs:
        fam, dim = c.rsplit("-", 1)
        rows.append([c, "yes" if "GCN" in fam else "no", dim, desc.get(fam, ""), f"{S[c]['n_params']:,}"])
    story += [P("5. The models", H1),
              P("Ten configurations are compared. The number after the name is how many input features it gets: "
                "93 = local only, 165 = local + aggregated. Comparing both shows whether the aggregated features help."),
              table(rows, [3.6, 1.7, 1.2, 7.4, 2.5]), Spacer(1, 4),
              P("For RF the \"parameters\" column counts tree nodes, so it is not comparable with the neural networks.", SMALL),
              P("5.1 HybridGCN (the proposed model)", H2), hybrid_diagram(),
              P("<b>Why two encoders?</b> The 93 local and 72 aggregated features describe different things (the "
                "transaction itself vs its neighbourhood) and have different scales and noise. Encoding them separately "
                "before mixing lets each get its own representation. The residual connections keep the local signal "
                "from being washed out by the graph layers (over-smoothing)."),
              P("<b>What a GCN layer does.</b> Each transaction's new representation is a weighted average of its own "
                "and its neighbours' representations, followed by a learned linear map. Two layers mean information "
                "from up to two hops away can reach each node."),
              PageBreak()]

    # 6 Experiments
    story += [P("6. The experiments: M1 and M2", H1),
              P("6.1 M1: shared default settings", H2),
              P("Every model is trained with the same settings (100 epochs maximum, learning rate 0.005), on 5 seeds "
                "(42, 123, 456, 789, 2026). This is a clean, feature-matched benchmark, but one shared setting may "
                "suit some models better than others. M1 is frozen and was independently verified."),
              P("6.2 M2: fair tuning, pre-registered", H2),
              P("M2 asks: <i>does the ranking survive if every model gets the same tuning effort?</i> The whole "
                "protocol was written down and committed to git <b>before</b> any M2 run "
                "(mode_a_elliptic/configs/m2_preregistration.yaml):"),
              *bullets(["20 random-search trials per configuration; trial 0 = the M1 defaults. Each trial is the mean "
                        "of two tuning seeds (1001, 1002), which are different from the final seeds.",
                        "Selection metric: validation PR-AUC. Ties go to fewer parameters.",
                        "Test labels are set to -1 before tuning starts, and no test metric is computed during tuning.",
                        "The selected settings are committed as a lock file "
                        "(mode_a_elliptic/configs/m2_selected_configs.json). The final run checks this in git.",
                        f"Final run: the locked settings on 10 seeds ({', '.join(map(str, seeds))}).",
                        "Four comparisons were declared in advance as primary: HybridGCN vs RF-165, vs MLP-93, vs "
                        "SparseGCN-165, and DirectedHybridGCN vs HybridGCN.",
                        "Test: two-sided exact Wilcoxon signed-rank on the 10 seed-paired differences, Holm-corrected "
                        "across the 4 comparisons, per metric; alpha = 0.05. Plus a hierarchical bootstrap that resamples "
                        "seeds and whole test timesteps."]),
              box("<b>Why pre-register?</b> With many models, settings and metrics it is easy, even without meaning to, "
                  "to keep the analysis that looks best. Fixing the plan first, and making the code refuse to run if the "
                  "plan or the selection changed, removes that freedom. Examiners value this highly."),
              PageBreak()]

    # 6.3 Tuning outcome
    trow = [["Config", "Selected hyperparameters", "Val PR-AUC (selected)", "Val PR-AUC (M1 default)"]]
    for c in cfgs:
        t = tune["configs"].get(c, {})
        hp = ", ".join(f"{k}={(round(v, 5) if isinstance(v, float) else v)}" for k, v in (t.get("hyperparameters") or {}).items())
        trow.append([c, hp, f"{t.get('mean_val_pr_auc', float('nan')):.3f}", f"{t.get('m1_default_mean_val_pr_auc', float('nan')):.3f}"])
    story += [P("6.3 What tuning selected", H2),
              P("Validation scores are optimistic: the same validation set was used to choose the settings. They are "
                "shown to explain the selection, not as results."),
              table(trow, [3.4, 8.6, 2.2, 2.2]), PageBreak()]

    # 7 Results
    rrow = [["Model", "F1 (illicit)", "Precision", "Recall", "PR-AUC", "ROC-AUC"]]
    order = sorted(cfgs, key=lambda c: -S[c]["pr_auc"]["mean"])
    for c in order:
        s = S[c]
        rrow.append([c, fmt(s["f1"]), fmt(s["precision"]), fmt(s["recall"]), fmt(s["pr_auc"]), fmt(s["roc_auc"])])
    m1s = m1.get("summary", {})
    story += [P("7. Results", H1),
              P(f"7.1 M2 test results (tuned, {len(seeds)} seeds)", H2),
              P("Test period ts 35-49, labeled transactions only, threshold fixed from validation. Mean ± SD over seeds, "
                "sorted by PR-AUC."),
              table(rrow, [3.8, 2.5, 2.5, 2.5, 2.5, 2.5], shade_rows=[1]), Spacer(1, 4),
              P("<b>How to read the metrics.</b> <i>Precision</i>: of the transactions flagged as illicit, the share that "
                "really are. <i>Recall</i>: of the truly illicit ones, the share that were caught. <i>F1</i>: the balance "
                "of the two at the chosen threshold. <i>PR-AUC</i>: precision-recall quality over all thresholds, the "
                "best single number for a rare class. <i>ROC-AUC</i> looks good even for weak models when the class is "
                "rare, so it is reported but not used for decisions.", SMALL),
              P("7.2 M1 (defaults) vs M2 (tuned)", H2),
              bar_chart(order, [m1s.get(c, {}).get("pr_auc", {}).get("mean") for c in order],
                        [S[c]["pr_auc"]["mean"] for c in order])]
    crow = [["Model", "M1 F1", "M2 F1", "M1 PR-AUC", "M2 PR-AUC"]]
    for c in order:
        r = stats.get("m1_comparison", {}).get(c, {})
        a = r.get("m1_5_seeds")
        b = r.get("m2_10_seeds")
        g = lambda d, m: "new in M2" if not d else f"{d[m]:.3f}"
        crow.append([c, g(a, "f1"), g(b, "f1"), g(a, "pr_auc"), g(b, "pr_auc")])
    story += [table(crow, [4.0, 3.0, 3.0, 3.0, 3.0]), Spacer(1, 4), P(text["m1_vs_m2"]), PageBreak()]

    # 7.3 primary comparisons
    prow = [["Comparison (a - b)", "Metric", "Mean diff ± SD", "a better (seeds)", "Holm p", "Bootstrap 95% CI", "Verdict"]]
    for r in stats["primary"]:
        hb = stats["hierarchical_bootstrap"][f"{r['a']} - {r['b']} | {r['metric']}"]
        sig = r["holm_p"] < 0.05
        verdict = ("a better" if r["mean_diff"] > 0 else "b better") + " (significant)" if sig else "no significant difference"
        prow.append([f"{r['a']} - {r['b']}", r["metric"].replace("pr_auc", "PR-AUC").replace("f1", "F1"),
                     f"{r['mean_diff']:+.3f} ± {r['sd_diff']:.3f}", f"{r['a_better_seeds']}/{r['n_seeds']}",
                     f"{r['holm_p']:.4f}", f"[{hb['ci95_low']:+.3f}, {hb['ci95_high']:+.3f}]", verdict])
    story += [P("7.3 The pre-declared comparisons", H2),
              P("These four comparisons were fixed before any test result existed, so they are the only ones that "
                "support confirmatory claims. Everything else is exploratory."),
              table(prow, [4.2, 1.5, 2.6, 1.5, 1.3, 2.6, 2.7]), Spacer(1, 4),
              P("<b>Note on the smallest possible p-value.</b> With 10 seed pairs, the exact Wilcoxon test can give at "
                "best p = 0.002 (all 10 differences in the same direction). After Holm correction over 4 comparisons the "
                "best is 0.008. So \"significant\" here means the direction was consistent across almost all seeds. The "
                "bootstrap interval also resamples test timesteps, so it shows how much the result depends on which weeks "
                "are in the test set; it is wide because there are only 15 test timesteps.", SMALL),
              P(text["primary"]), PageBreak()]

    # 8 Over time
    pt = stats["per_timestep"]
    uts = sorted(pt["support"], key=int)
    show = [c for c in ("RF-165", "MLP-93", "HybridGCN-165", "DirectedHybridGCN-165", "SparseGCN-165") if c in cfgs]
    series = {c: [pt["per_timestep"][c][t]["f1"]["mean"] or 0 for t in uts] for c in show}
    wrow = [["Model", "F1 early (35-42)", "F1 late (43-49)", "Recall early", "Recall late"]]
    for c in order:
        w = pt["windows"][c]
        wrow.append([c, fmt(w["early"]["f1"]), fmt(w["late"]["f1"]), fmt(w["early"]["recall"]), fmt(w["late"]["recall"])])
    sup = pt["support"]
    story += [P("8. Detection over time: the timestep 43 collapse", H1),
              P("Mean F1 per test timestep (M2, tuned models):"), timestep_chart(series, [int(t) for t in uts]),
              table([["ts"] + uts, ["illicit"] + [str(sup[t]["illicit"]) for t in uts],
                     ["labeled"] + [str(sup[t]["labeled"]) for t in uts]], [1.3] + [1.0] * len(uts)),
              Spacer(1, 6), table(wrow, [4.0, 3.1, 3.1, 3.1, 3.1]), Spacer(1, 6),
              P(text["collapse"]),
              box("<b>What you can and cannot say.</b> You can say: every model, tuned or not, stops detecting illicit "
                  "transactions from timestep 43. You can mention that the literature links this to the shutdown of a "
                  "large dark market around that time. You cannot say this project <i>proved</i> that cause, or that it "
                  "is \"concept drift\" in the strict sense; that was not tested. Timesteps 45 and 46 have only 5 and 2 "
                  "illicit transactions, so their F1 values mean almost nothing.", bg=WARN_BG),
              PageBreak()]

    # 9 M3
    if m3 and m3x:
        xr = [["Feature", "Shape it describes", "Illicit", "Licit", "Illicit / licit", "Max corr with 165"]]
        meaning = {"log_in_degree": "transactions paying in (mean count)", "log_out_degree": "transactions paid (mean count)",
                   "fan_in": "many in, few out: sweep-like", "fan_out": "one pays many", "chain_hop": "1 in, 1 out: peel-chain hop",
                   "log_chain_length": "length of the chain it sits in", "split_rejoin": "split then re-merge: wash-like proxy",
                   "log_two_hop_sources": "transactions 2 steps upstream"}
        for r in m3x["features"]:
            ratio = "n/a" if r["ratio_illicit_to_licit"] is None else f"{r['ratio_illicit_to_licit']:.2f}"
            xr.append([r["feature"], meaning.get(r["feature"], ""), f"{r['illicit_mean']:.3f}", f"{r['licit_mean']:.3f}",
                       ratio, f"{r['max_abs_corr_with_165']:.2f}"])
        M = m3["summary"]
        mr = [["Model", "Features", "F1", "PR-AUC", "ROC-AUC"]]
        feat_of = {"RF-173": "165 + 8", "HybridGCN-173": "165 + 8", "MLP-101": "93 + 8", "RF-101": "93 + 8", "RF-8": "8 only",
                   "RF-165": "165 (M2)", "HybridGCN-165": "165 (M2)", "MLP-93": "93 (M2)", "RF-93": "93 (M2)"}
        for c in ["RF-165", "RF-173", "RF-93", "RF-101", "RF-8", "MLP-93", "MLP-101", "HybridGCN-165", "HybridGCN-173"]:
            if c in M:
                mr.append([c, feat_of.get(c, ""), fmt(M[c]["f1"]), fmt(M[c]["pr_auc"]), fmt(M[c]["roc_auc"])])
        pr = [["Comparison (a - b)", "Metric", "Mean diff ± SD", "a better (seeds)", "Holm p", "Bootstrap 95% CI", "Verdict"]]
        for r in m3["primary"]:
            hb = m3["hierarchical_bootstrap"][f"{r['a']} - {r['b']} | {r['metric']}"]
            sig = r["holm_p"] < 0.05
            verdict = ("features help (significant)" if r["mean_diff"] > 0 else "features hurt (significant)") if sig else "no significant effect"
            pr.append([f"{r['a']} - {r['b']}", r["metric"].replace("pr_auc", "PR-AUC").replace("f1", "F1"),
                       f"{r['mean_diff']:+.3f} ± {r['sd_diff']:.3f}", f"{r['a_better_seeds']}/{r['n_seeds']}",
                       f"{r['holm_p']:.4f}", f"[{hb['ci95_low']:+.3f}, {hb['ci95_high']:+.3f}]", verdict])
        story += [P("9. Follow-up experiments: M3 features, M4 ensembles", H1),
                  P("An early version of the project glued 13 Mode B heuristic flags onto Elliptic (178 features). That was "
                    "invalid (RB-03): Elliptic edges are not UTXO address transactions, the flags sat on the wrong rows, and 8 "
                    "of 13 were constant. M3 asks the same question correctly: it computes <b>8 structural pattern features "
                    "from the edge list only</b> (no labels, no addresses, no amounts), checked by tests for correct values, "
                    "row alignment and no future information, and pre-registered in git before any primary M3 run."),
                  box("These are <b>shape-based proxies</b>. A \"chain hop\" looks like one step of a peeling chain, but without "
                      "BTC amounts nobody can confirm it is one. So the claim is \"chain-like shapes help or do not help\", never "
                      "\"peeling chains detected\".", bg=WARN_BG),
                  P("9.1 First look (training period only)", H2),
                  P(f"Training period ts 1-30, {m3x['n_illicit']:,} illicit and {m3x['n_licit']:,} licit transactions. "
                    "Binary features show the share of transactions with that shape; the others show a mean count. "
                    "The last column is the largest correlation with any of the 165 existing features (low = new information)."),
                  table(xr, [3.3, 4.6, 1.6, 1.6, 2.0, 2.3]), Spacer(1, 4), P(text.get("m3_explore", ""), SMALL),
                  P("9.2 Test results (10 seeds, M2 hyperparameters, no new tuning)", H2),
                  table(mr, [3.6, 2.6, 3.4, 3.4, 3.4]), Spacer(1, 6),
                  KeepTogether([P("9.3 Pre-declared comparisons", H2), table(pr, [3.9, 1.6, 2.5, 1.5, 1.4, 2.6, 2.9])]),
                  Spacer(1, 6),
                  P(text.get("m3", ""))]

    # 9b M4
    if m4:
        M = m4["summary"]
        names = {"RF-165": "Random forest alone (M2)", "ENS-Hybrid+RF": "HybridGCN + RF (average)",
                 "ENS-MLP+RF": "MLP + RF (control)", "ENS-Directed+RF": "Directed HybridGCN + RF",
                 "ENS-Hybrid+RF-valw": "HybridGCN + RF (weight from validation)", "HybridGCN-165": "HybridGCN alone (M2)"}
        er = [["Model", "F1", "PR-AUC", "Precision", "Recall"]]
        for c in ["RF-165", "ENS-Hybrid+RF", "ENS-MLP+RF", "ENS-Directed+RF", "ENS-Hybrid+RF-valw", "HybridGCN-165"]:
            if c in M:
                er.append([names[c], fmt(M[c]["f1"]), fmt(M[c]["pr_auc"]), fmt(M[c]["precision"]), fmt(M[c]["recall"])])
        pr4 = [["Comparison (a - b)", "Metric", "Mean diff ± SD", "a better (seeds)", "Holm p", "Bootstrap 95% CI", "Verdict"]]
        for r in m4["primary"]:
            hb = m4["hierarchical_bootstrap"][f"{r['a']} - {r['b']} | {r['metric']}"]
            sig = r["holm_p"] < 0.05
            verdict = ("a better (significant)" if r["mean_diff"] > 0 else "b better (significant)") if sig else "no significant difference"
            pr4.append([f"{r['a']} - {r['b']}", r["metric"].replace("pr_auc", "PR-AUC").replace("f1", "F1"),
                        f"{r['mean_diff']:+.3f} ± {r['sd_diff']:.3f}", f"{r['a_better_seeds']}/{r['n_seeds']}",
                        f"{r['holm_p']:.4f}", f"[{hb['ci95_low']:+.3f}, {hb['ci95_high']:+.3f}]", verdict])
        story += [P("9.4 M4: can HybridGCN win as part of a team?", H2),
                  P("Idea: average the probabilities of HybridGCN and the random forest (no new training; threshold "
                    "re-chosen on validation as in M2). An MLP + RF ensemble is the control, to see whether any gain comes "
                    "from the graph model or just from combining two models. The plan was committed in git before any "
                    "ensemble result was computed; the idea itself came after seeing the M2 results, which is disclosed."),
                  table(er, [6.2, 2.6, 2.6, 2.4, 2.4]), Spacer(1, 6),
                  KeepTogether([P("9.5 M4 pre-declared comparisons", H2), table(pr4, [4.2, 1.5, 2.5, 1.5, 1.4, 2.6, 2.7])]),
                  Spacer(1, 6), P(text.get("m4", "")), PageBreak()]

    # 9c M5
    if m5:
        M = m5["summary"]
        order5 = ["V0_Original", "V1_NoGraph", "V2_EnhancedEncoder", "V3_GatedFusion", "V4_AdaptiveProp",
                  "V5_MultiScale", "V6_MultiAggregator", "V7_AdvancedFull", "MLP-93", "RF-165"]
        what = {"V0_Original": "original design, re-tuned", "V1_NoGraph": "graph branch removed",
                "V2_EnhancedEncoder": "residual MLP encoders", "V3_GatedFusion": "learned fusion gate",
                "V4_AdaptiveProp": "direction-aware adaptive propagation", "V5_MultiScale": "multi-scale hops",
                "V6_MultiAggregator": "mean + max + SD aggregation", "V7_AdvancedFull": "V4 + V5 + V6 + MLP head",
                "MLP-93": "M2 baseline", "RF-165": "M2 baseline"}
        er = [["Variant", "What changes", "F1", "PR-AUC", "Params"]]
        for c in order5:
            if c in M:
                er.append([c, what[c], fmt(M[c]["f1"]), fmt(M[c]["pr_auc"]), f"{M[c].get('n_params', 0):,}"])
        pr5 = [["Comparison (a - b)", "Metric", "Mean diff ± SD", "a better (seeds)", "Holm p", "Bootstrap 95% CI", "Verdict"]]
        for r in m5["primary"]:
            hb = m5["hierarchical_bootstrap"][f"{r['a']} - {r['b']} | {r['metric']}"]
            sig = r["holm_p"] < 0.05
            verdict = ("a better (significant)" if r["mean_diff"] > 0 else "b better (significant)") if sig else "no significant difference"
            pr5.append([f"{r['a'].split('_')[0]} - {r['b'].split('_')[0]}", r["metric"].replace("pr_auc", "PR-AUC").replace("f1", "F1"),
                        f"{r['mean_diff']:+.3f} ± {r['sd_diff']:.3f}", f"{r['a_better_seeds']}/{r['n_seeds']}",
                        f"{r['holm_p']:.4f}", f"[{hb['ci95_low']:+.3f}, {hb['ci95_high']:+.3f}]", verdict])
        story += [P("9.6 M5: can a better architecture close the gap?", H2),
                  P("M5 upgrades HybridGCN with five switchable components and measures each one separately (an ablation). "
                    "V1-V6 each change one thing relative to V0 (the original design, re-tuned). V7 combines every component "
                    "that beat V0 by at least 0.005 on validation. Everything was chosen on validation only; the plan and the "
                    "selected configurations were committed in git before the test set was used once. M5 is post hoc "
                    "(motivated by the M2 result), which is disclosed."),
                  table(er, [4.0, 5.2, 2.6, 2.6, 1.8]), Spacer(1, 6),
                  KeepTogether([P("9.7 M5 pre-declared comparisons", H2), table(pr5, [2.6, 1.5, 2.5, 1.6, 1.4, 2.8, 3.6])]),
                  Spacer(1, 6), P(text.get("m5", "")), PageBreak()]

    # 10 Reproducibility
    story += [P("10. Reproducibility", H1),
              P("A result is only useful if someone else can get it again. The project stores, for every (model, seed) "
                "of the final run: the checkpoint, the selected epoch, the threshold, the exact test and validation "
                "probabilities, the scaler, and a provenance file (git commit, data hashes, settings)."),
              P(text["repro"]), PageBreak()]

    # 10 Explainability
    story += [P("11. Explainability", H1),
              P("For an investigator a score alone is not enough: they need to know <i>why</i> a transaction was "
                "flagged. mode_a_elliptic/explain.py provides four tools:"),
              *bullets(["<b>Feature attribution</b> (Gradient x Input, and Integrated Gradients): which input features "
                        "pushed the score towards \"illicit\" for this transaction.",
                        "<b>Fund-flow subgraph:</b> the 1-hop and 2-hop neighbourhood of the transaction (who paid it, "
                        "whom it paid), with the model's scores.",
                        "<b>Perturbation check:</b> mask the top features (or remove edges) and measure how much the "
                        "predicted probability changes. If masking the \"important\" features changes nothing, the "
                        "explanation is not faithful.",
                        "<b>Case report:</b> a structured summary with caveats."]),
              P(text["explain"]),
              box("<b>Wording rule.</b> Attributions describe what the model is sensitive to, not what caused anything. "
                  "A high score is a lead for a human investigator, not evidence of a crime. Older project documents "
                  "called these reports \"court-admissible\"; that claim was withdrawn (bug log RB-12). Also, Elliptic "
                  "features are anonymised, so an attribution says \"local feature 53 mattered\", not \"the fee was high\".",
                  bg=WARN_BG),
              PageBreak()]

    # 11 Mode B
    story += [P("12. Mode B: rule-based UTXO forensics", H1),
              P("Mode B is a separate tool. It takes raw Bitcoin transactions (CSV with transaction_id, input addresses "
                "and values, output addresses and values) and applies classic blockchain-forensics heuristics. It uses "
                "no machine learning and no Elliptic data."),
              table([["Step", "What it does", "Why"],
                     ["Change-address heuristics (3)", "Excess Input Filter, Large Value Examiner (threshold 0.85), "
                      "First Time Recipient: guess which output is the change returning to the sender",
                      "the change address belongs to the sender, which links addresses"],
                     ["Address clustering", "Union-Find (DSU) merges addresses spent together as inputs "
                      "(common-input-ownership) and the detected change addresses", "groups addresses into likely entities"],
                     ["Sweep detection", "many inputs consolidated into one output", "wallet draining / consolidation"],
                     ["Wash trading", "after clustering: funds that never leave the sender's own cluster",
                      "fake volume, self-dealing"],
                     ["Peeling chains", "a chain of 1-input / 2-output hops, each peeling off a small amount",
                      "a common laundering pattern"],
                     ["Output", "results JSON + interactive D3.js dashboard (transaction view and cluster view) + "
                      "29-D feature CSV / graph NPZ", "visual exploration by an analyst"]],
                    [3.4, 8.2, 4.8]),
              Spacer(1, 6),
              P("Pipeline: load CSV -> pre-scan peeling chains -> heuristics + DSU clustering -> wash-trading pass -> "
                "btc_results.json -> self-contained HTML dashboard. Code: mode_b_bitcoin/tangle_heuristic_mapper.py "
                "(logic), tangle_renderer.py (GUI), main.py. Full details: docs/mode_b/TangleForensix_Documentation.md."),
              box("<b>Limits of Mode B.</b> The demo data is synthetic, so Mode B shows that the heuristics are "
                  "implemented correctly, not how accurate they are on real crime. Heuristics such as "
                  "common-input-ownership are known to fail on CoinJoin transactions. The experimental \"train-npz\" "
                  "command trains a GNN on labels produced by the heuristics themselves, which is circular (RB-05); it is "
                  "marked NOT VALIDATED and is not part of the results. An older pipeline that mixed Elliptic edges into "
                  "Mode B was invalid (RB-03/RB-04) and is archived.", bg=WARN_BG),
              PageBreak()]

    # 12 Conclusions
    story += [P("13. Honest conclusions and limitations", H1), P("13.1 What the evidence supports", H2)]
    story += bullets(text["conclusions"])
    story += [P("13.2 Limitations", H2)]
    story += bullets(["One dataset (Elliptic) and one temporal split.",
                      "Validation (ts 31-34) is used for early stopping, tuning and the threshold, so validation "
                      "scores are optimistic.",
                      "All Elliptic edges are within one timestep, so the graph allows looking at same-week neighbours. "
                      "This is built into the dataset.",
                      "Model sizes are not matched (RB-23); parameter counts are reported but not equalised.",
                      "Only 15 test timesteps, and the last 7 contain almost no detectable signal, so uncertainty about "
                      "\"how well would this work next year\" is large.",
                      "Features are anonymised, which limits what explanations can tell a human.",
                      "Leakage tests do not cover every runner at full settings (RB-25). The old ablation script is "
                      "broken (RB-16) and superseded by the M1 feature-matched grid."])
    story += [P("13.3 Claims checklist", H2), table(text["claims"], [12.4, 4.0]), PageBreak()]

    # 13 Structure & run
    story += [P("14. Project structure and how to run everything", H1),
              table([["Path", "Contents"],
                     ["app/main.py", "single entry point: python -m app.main {mode-a, mode-b} &lt;command&gt;"],
                     ["mode_a_elliptic/", "Mode A: data loading, models.py, training, experiment_grid.py (M1), m2/ "
                      "(tune, final, reproduce, stats), explain.py, tests/"],
                     ["mode_a_elliptic/configs/", "m2_preregistration.yaml (protocol), m2_selected_configs.json (lock)"],
                     ["mode_b_bitcoin/", "Mode B: heuristics, clustering, renderer, feature extractor, tests/"],
                     ["shared/", "code used by both modes (for example evaluate.py)"],
                     ["outputs/mode_a/runs/", "one folder per run: provenance.json, runs/trials, predictions, "
                      "checkpoints, summaries"],
                     ["docs/", "mode_a/ (dataset audit, protocol, architecture, explainability), research/ (M1 "
                      "verification, M2 plan, results draft), RESEARCH_BUG_LOG.md"],
                     ["archive/", "old and invalid code, kept only for history"],
                     ["src/", "compatibility shims to old import paths; no logic"]], [4.6, 11.8]),
              P("14.1 Commands", H2),
              table([["Goal", "Command"],
                     ["List commands", "python -m app.main mode-a   /   python -m app.main mode-b"],
                     ["Audit the dataset", "python -m app.main mode-a audit-data"],
                     ["Leakage tests (synthetic)", "python -m app.main mode-a verify-leakage"],
                     ["M1 benchmark", "python -m app.main mode-a experiment-grid --run-id &lt;id&gt;"],
                     ["M2 tuning", "python -m app.main mode-a m2-tune --run-id m2_tune_&lt;id&gt; [--resume]"],
                     ["M2 final (needs committed lock)", "python -m app.main mode-a m2-final --run-id m2_final_&lt;id&gt; [--resume]"],
                     ["Reproducibility", "python -m app.main mode-a m2-reproduce reload --final outputs/mode_a/runs/&lt;final&gt;"],
                     ["Statistics", "python -m app.main mode-a m2-stats --final outputs/mode_a/runs/&lt;final&gt;"],
                     ["Mode B full pipeline", "python -m app.main mode-b analyze --input data/mode_b/synthetic/btc_transactions.csv"],
                     ["Unit tests", "python -m pytest mode_a_elliptic/tests mode_b_bitcoin/tests"]], [4.6, 11.8]),
              P("The Elliptic CSVs must be in data/elliptic_bitcoin_dataset/. Training runs are long (the M2 tuning "
                "took several hours on CPU).", SMALL),
              PageBreak()]

    # 14 Q&A
    story += [P("15. Likely examiner questions", H1)]
    for q, a in text["qa"]:
        story.append(KeepTogether([P(f"<b>Q: {q}</b>", BODY), P(a, ParagraphStyle("A", parent=BODY, leftIndent=12))]))
    story.append(PageBreak())

    # 15 Glossary
    story += [P("16. Glossary", H1),
              table([["Term", "Meaning"],
                     ["Illicit / licit", "labeled as linked to crime (ransomware, scams, dark markets...) / to legitimate entities"],
                     ["UTXO", "unspent transaction output: Bitcoin's way of storing coins; a transaction spends earlier outputs"],
                     ["GCN", "graph convolutional network: a neural network that mixes each node's features with its neighbours'"],
                     ["Message passing", "one round of nodes exchanging information with neighbours (one GCN layer)"],
                     ["Over-smoothing", "after many graph layers, all nodes look alike; residual connections reduce it"],
                     ["Focal loss", "a loss that focuses training on hard examples; helps with class imbalance"],
                     ["Seed", "the random starting point; different seeds give slightly different models"],
                     ["Early stopping", "stop training when validation stops improving; keep the best epoch"],
                     ["PR-AUC", "area under the precision-recall curve (average precision)"],
                     ["Wilcoxon signed-rank", "a test of whether paired differences are consistently above or below zero"],
                     ["Holm correction", "adjusts p-values when several tests are run, to avoid false positives"],
                     ["Hierarchical bootstrap", "resampling at more than one level (seeds and timesteps) to estimate uncertainty"],
                     ["Pre-registration", "writing the analysis plan down before running the experiment"],
                     ["Provenance", "the record of exactly which code, data and settings produced a result"],
                     ["DSU / Union-Find", "a data structure that merges sets quickly; used to cluster addresses in Mode B"]],
                    [4.0, 12.4])]

    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title="BTxC Forensix: project guide", author="BTxC Forensix")
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stats", required=True)
    p.add_argument("--tune", default="outputs/mode_a/runs/m2_tune_20261115/selected_configs.json")
    p.add_argument("--m1", default="outputs/mode_a/runs/m1_baseline_20261115/summary.json")
    p.add_argument("--repro", default=None)
    p.add_argument("--cases", default=None)
    p.add_argument("--m3-stats", default=None)
    p.add_argument("--m3-explore", default=None)
    p.add_argument("--m4-stats", default=None)
    p.add_argument("--m5-stats", default=None)
    p.add_argument("--text", required=True, help="JSON with the interpretive text (written after reading the results)")
    p.add_argument("--out", default="docs/BTxC_Forensix_Project_Guide.pdf")
    a = p.parse_args(argv)
    load = lambda f: json.load(open(f, encoding="utf-8")) if f and os.path.exists(f) else None
    build(load(a.stats), load(a.tune), load(a.m1) or {}, load(a.repro), load(a.cases), load(a.text), a.out,
          load(a.m3_stats), load(a.m3_explore), load(a.m4_stats), load(a.m5_stats))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
