"""
mode_a_elliptic/m12/explain.py
------------------------------
Milestone M12, Phase 6 (pre-registered as DESCRIPTIVE, run after `m12 stats`, never used for selection):

  * permutation importance on the VALIDATION rows (ts 31-34) of the saved HGB-C51AbTNP checkpoint (default seed 42):
    each retained pattern column is permuted jointly with its four within-timestep neighbour aggregates
    (same row permutation), plus whole blocks (all patterns, forwarding group, taint, address flags) for context;
    importance = drop in validation PR-AUC, mean over repeats;
  * case studies: correctly flagged illicit TEST transactions (score >= the validation threshold) with a non-zero
    forwarding column, preferring a forwarding chain; a plain-language explanation of each non-zero pattern and a
    D3-ready JSON (nodes / links) of the causal local address-transaction subgraph (inputs, their payers up to two
    hops back, outputs; only transactions with timestep <= the case's timestep). Labels of neighbouring
    transactions are shown only for ts <= 34 (the label horizon of the test period).

Usage: python -m mode_a_elliptic.m12.explain --final outputs/mode_a/runs/m12_final_20261210
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from mode_a_elliptic.address_features import _encode
from mode_a_elliptic.m2 import checkpoints as K
from mode_a_elliptic.m2 import common as C
from mode_a_elliptic.m9 import run as M9
from mode_a_elliptic.m12 import run as R
from mode_a_elliptic.pattern_features import FORWARDING_COLUMNS, PATTERN_FEATURE_NAMES

MODEL = "HGB-C51AbTNP"
N_C51, N_FLAGS, N_TAINT = 51, 5, 10


def _describe(name: str, v: float) -> str:
    hops = int(round(np.expm1(v)))
    return {
        "fwd_1to1": "simple transfer: exactly one input address and one output address",
        "fwd_chain_len": f"hop {hops + 1} of a 1->1 forwarding chain ({hops} earlier 1->1 hop{'s' if hops != 1 else ''})",
        "fwd_root_split": "the forwarding chain started from a transaction that split funds into 2 or more outputs",
        "both_outputs_fresh": "every output goes to an address never seen in an earlier timestep",
        "pass_through_in": f"{v:.0%} of the input addresses were paid in the same timestep (funds passed straight through)",
        "pass_through_out": "an output address is spent again within the same timestep",
        "peel_chain_len": f"{hops} earlier hop{'s' if hops != 1 else ''} of a peel chain",
        "fan_out": "splits funds from 1-2 inputs into 5 or more outputs",
        "cluster_merge_count": f"its inputs join {hops} previously separate address clusters",
        "round_trip_2": "pays back into the address cluster that funded it within two hops",
        "cluster_sweep_share": f"{v:.0%} of the input cluster's earlier transactions were sweeps",
    }[name]


def _groups(retained: List[str], width: int) -> Dict[str, List[int]]:
    """Column indices in the C51AbTP+N matrix: base column j and its aggregates at width + 2 + k * width + j."""
    off = N_C51 + N_FLAGS + N_TAINT

    def cols(js):
        return sorted(j2 for j in js for j2 in [j] + [width + 2 + k * width + j for k in range(4)])
    g = {f"pattern:{c}": cols([off + i]) for i, c in enumerate(retained)}
    g["block:all_patterns"] = cols(range(off, off + len(retained)))
    g["block:forwarding_group"] = cols([off + i for i, c in enumerate(retained) if c in FORWARDING_COLUMNS])
    g["block:taint"] = cols(range(N_C51 + N_FLAGS, off))
    g["block:address_flags"] = cols(range(N_C51, N_C51 + N_FLAGS))
    return g


def permutation_importance(model, X: np.ndarray, y: np.ndarray, groups: Dict[str, List[int]], n_repeats: int,
                           seed: int = 0) -> Dict[str, Dict[str, float]]:
    base = float(average_precision_score(y, R._predict(model, X)))
    rng = np.random.default_rng(seed)
    out = {"_baseline_val_pr_auc": {"value": base}}
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, cols] = X[perm][:, cols]
            drops.append(base - float(average_precision_score(y, R._predict(model, Xp))))
        out[name] = {"mean_drop": float(np.mean(drops)), "sd_drop": float(np.std(drops, ddof=1)) if n_repeats > 1 else 0.0}
    return out


def _subgraph(v: int, d, a_in, n_in, a_out, n_out, addr_names, max_payers: int = 8) -> Dict[str, Any]:
    """Causal local subgraph around tx v: its addresses, payers of its inputs up to two hops (ts <= ts[v])."""
    ts, ids, y = d.ds.timesteps, d.ds.node_ids, d.ds.labels
    t = int(ts[v])
    by_in: Dict[int, List[int]] = {}
    by_out: Dict[int, List[int]] = {}
    for n, a in zip(n_in, a_in):
        by_in.setdefault(int(n), []).append(int(a))
    payers_of: Dict[int, List[int]] = {}
    for n, a in zip(n_out, a_out):
        by_out.setdefault(int(n), []).append(int(a))
        payers_of.setdefault(int(a), []).append(int(n))
    txs, links, addrs = {v}, set(), set()
    frontier = [v]
    for _ in range(2):
        nxt = []
        for x in frontier:
            for a in by_in.get(x, []):
                addrs.add(a)
                links.add((f"a{a}", f"t{x}"))
                ps = sorted((p for p in payers_of.get(a, []) if p != x and ts[p] <= t), key=lambda p: (ts[p], ids[p]))[-max_payers:]
                for p in ps:
                    links.add((f"t{p}", f"a{a}"))
                    if p not in txs:
                        txs.add(p)
                        nxt.append(p)
        frontier = nxt
    for a in by_out.get(v, []):
        addrs.add(a)
        links.add((f"t{v}", f"a{a}"))

    def lab(x):
        if ts[x] > 34:
            return "hidden (test period)" if x != v else "illicit"
        return {1: "illicit", 0: "licit"}.get(int(y[x]), "unknown")
    nodes = [{"id": f"t{x}", "type": "tx", "txId": int(ids[x]), "timestep": int(ts[x]), "n_in": len(by_in.get(x, [])),
              "n_out": len(by_out.get(x, [])), "label": lab(x), "is_case": x == v} for x in sorted(txs)]
    nodes += [{"id": f"a{a}", "type": "address", "address": addr_names[a]} for a in sorted(addrs)]
    return {"nodes": nodes, "links": [{"source": s, "target": tg} for s, tg in sorted(links)]}


def main(argv: Optional[List[str]] = None):
    p = argparse.ArgumentParser(description="M12 Phase 6: descriptive explainability of the M12 model.")
    p.add_argument("--final", required=True)
    p.add_argument("--prereg", default=R.DEFAULT_PREREG)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--address-dir", default=M9.DEFAULT_ADDRESS_DIR)
    p.add_argument("--out-root", default="outputs/mode_a/runs")
    p.add_argument("--run-id", default=None)
    p.add_argument("--n-repeats", type=int, default=5)
    p.add_argument("--n-cases", type=int, default=8)
    p.add_argument("--allow-uncommitted", action="store_true", help="TESTS ONLY: skip the edge-list SHA-256 check")
    a = p.parse_args(argv)

    pre, sha = R.load_prereg(a.prereg)
    m2pre = R._check(pre, a.address_dir, strict=not a.allow_uncommitted)
    retained = pre["protocol"]["pattern_columns"]
    d, base = R.load(m2pre, a.data_dir, a.address_dir, False, retained)
    sp, ts, y = d.sp, d.ds.timesteps, d.ds.labels
    ck = K.load_checkpoint(os.path.join(a.final, "checkpoints", MODEL, f"seed{a.seed}.joblib"))
    model, thr = ck["estimator"], float(ck["threshold"])
    H = pre["protocol"]["taint_horizons"]
    X_fit = d.X(pre["configs"][MODEL]["features"], int(H["fit_and_threshold"]), y)
    X_test = d.X(pre["configs"][MODEL]["features"], int(H["test"]), y)
    saved = np.load(os.path.join(a.final, "predictions", f"{MODEL}_seed{a.seed}.npz"))
    test_p = R._predict(model, X_test[sp.test_mask])
    reproduce = float(np.max(np.abs(test_p - saved["test_probs"])))

    width = N_C51 + N_FLAGS + N_TAINT + len(retained)
    assert X_fit.shape[1] == 5 * width + 2, X_fit.shape
    imp = permutation_importance(model, X_fit[sp.val_mask], y[sp.val_mask], _groups(retained, width), a.n_repeats)

    # case studies
    test_idx = np.where(sp.test_mask)[0]
    Pc = {c: d.P[:, PATTERN_FEATURE_NAMES.index(c)] for c in retained}
    hit = (y[test_idx] == 1) & (test_p >= thr)
    chain = Pc["fwd_chain_len"][test_idx] > 0
    one = Pc["fwd_1to1"][test_idx] > 0
    order = np.argsort(-test_p, kind="stable")
    picks = [i for i in order if hit[i] and chain[i]][: a.n_cases]
    picks += [i for i in order if hit[i] and one[i] and not chain[i]][: a.n_cases - len(picks)]
    a_in, n_in, a_out, n_out, _, _ = _encode(d.ins, d.outs, d.ds.node_ids, ts)
    addr_names = pd.factorize(pd.concat([d.ins["address"], d.outs["address"]], ignore_index=True))[1]
    out = os.path.join(a.out_root, a.run_id or "m12_explain_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    R.C.assert_not_frozen(out, pre)
    os.makedirs(os.path.join(out, "cases"), exist_ok=False)
    cases = []
    for i in picks:
        v = int(test_idx[i])
        expl = [_describe(c, float(Pc[c][v])) for c in retained if Pc[c][v] != 0]
        sub = _subgraph(v, d, a_in, n_in, a_out, n_out, addr_names)
        C.write_json(os.path.join(out, "cases", f"{int(d.ds.node_ids[v])}.json"), sub)
        cases.append({"txId": int(d.ds.node_ids[v]), "timestep": int(ts[v]), "score": float(test_p[i]), "threshold": thr,
                      "patterns": {c: float(Pc[c][v]) for c in retained if Pc[c][v] != 0}, "explanation": expl,
                      "subgraph_nodes": len(sub["nodes"]), "subgraph": f"cases/{int(d.ds.node_ids[v])}.json"})
    tested = {"illicit_flagged": int(hit.sum()), "flagged_with_forwarding_chain": int((hit & chain).sum()),
              "flagged_1to1": int((hit & one).sum()), "illicit_test_with_chain": int(((y[test_idx] == 1) & chain).sum()),
              "illicit_test_1to1": int(((y[test_idx] == 1) & one).sum()), "illicit_test": int((y[test_idx] == 1).sum())}
    res = {"model": MODEL, "seed": a.seed, "final_dir": a.final, "preregistration_sha256": sha,
           "checkpoint_reproduces_saved_test_probs_max_abs_diff": reproduce, "importance_val_ts31_34": imp,
           "test_coverage_counts": tested, "cases": cases}
    C.write_json(os.path.join(out, "explain.json"), res)
    L = [f"# M12 explainability ({MODEL}, seed {a.seed}; descriptive)", "",
         f"Checkpoint reproduces saved test probabilities: max |diff| = {reproduce:.2e}.", "",
         f"## Permutation importance on validation rows ts 31-34 (baseline PR-AUC {imp['_baseline_val_pr_auc']['value']:.4f}; "
         f"{a.n_repeats} repeats; column + its 4 neighbour aggregates permuted jointly)", "",
         "| Group | Mean PR-AUC drop | SD |", "|---|---|---|"]
    for k, v in sorted(((k, v) for k, v in imp.items() if not k.startswith("_")), key=lambda kv: -kv[1]["mean_drop"]):
        L.append(f"| {k} | {v['mean_drop']:+.4f} | {v['sd_drop']:.4f} |")
    L += ["", "## Test-period coverage (counts)", "", "```", json.dumps(tested, indent=1), "```", "", "## Case studies", ""]
    for c in cases:
        L.append(f"- **tx {c['txId']}** (ts {c['timestep']}, score {c['score']:.3f} >= {c['threshold']:.3f}): " + "; ".join(c["explanation"])
                 + f". Subgraph: `{c['subgraph']}` ({c['subgraph_nodes']} nodes).")
    with open(os.path.join(out, "explain.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"[m12-explain] -> {out}")
    return out


if __name__ == "__main__":
    main()
