"""
mode_a_elliptic/m6/dev.py
-------------------------
M6 development runner: rolling-origin cross-validation inside ts 1-34 ONLY. Test labels are masked
before anything else happens, so no experiment run here can read the test period.

Experiment spec (JSON list; one object per experiment):
  {"name": "...", "kind": "gnn" | "rf", "transform": "standard|quantile|slog|clip",
   "flags": {...AdvancedHybridGCN switches...}, "hp": {...}, "recipe": {...}, "seeds": [1001, 1002]}

For every experiment and fold it records the validation AP of each seed and of the seed-averaged
(ensemble) probabilities, and appends one line to <out>/results.jsonl.

  python -m mode_a_elliptic.m6.dev --spec specs.json --out outputs/mode_a/runs/m6_dev [--only name ...]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch

from mode_a_elliptic.m6 import core

DEVICE = "cpu"
T2G = {}


def run_experiment(exp: Dict[str, Any], periods: List[core.Period]) -> Dict[str, Any]:
    seeds = [int(s) for s in exp.get("seeds", [1001, 1002])]
    folds = []
    t0 = time.time()
    for P, (k, v) in zip(periods, core.FOLDS[:len(periods)]):
        yv = P.y[P.eval_sets["val"]].numpy()
        per_seed, probs, info = [], [], []
        for s in seeds:
            kind = exp.get("kind", "gnn")
            if kind == "rf":
                p = core.rf_probs(P, s, **exp.get("rf", {}))
                info.append({})
            elif kind == "tree":
                p = core.tree_probs(P, s, exp.get("tree", "hgb"), tree_kw=exp.get("tree_kw"))
                info.append({})
            elif kind == "tree2gnn":
                key = (id(P), s)
                if key not in T2G:
                    T2G.clear()
                    T2G[key] = core.with_tree_scores(P, s, exp.get("tree", "hgb"), exp.get("tree_kw"))
                res = core.train_model(T2G[key], exp["flags"], exp["hp"], exp.get("recipe", {}), s, device=DEVICE)
                p = res["probs"]["val"]
                info.append({"best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"]})
            elif kind == "stack":
                p = core.stack_probs(P, exp["flags"], exp["hp"], exp.get("recipe", {}), s, tree=exp.get("tree", "rf"),
                                     device=DEVICE, tree_kw=exp.get("tree_kw"))["val"]
                info.append({})
            else:
                res = core.train_model(P, exp["flags"], exp["hp"], exp.get("recipe", {}), s, device=DEVICE)
                p = res["probs"]["val"]
                info.append({"best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"]})
            probs.append(p)
            per_seed.append(core.score(yv, p)["ap"])
        ens = core.score(yv, np.mean(probs, axis=0))
        folds.append({"fold": f"<={k}->{k + 1}-{v}", "ap_seeds": per_seed, "ap_mean": float(np.mean(per_seed)),
                      "ap_ens": ens["ap"], "f1_ens_oracle": ens["f1_oracle"], "info": info})
    return {"name": exp["name"], "spec": exp, "folds": folds,
            "cv_ap_mean": float(np.mean([f["ap_mean"] for f in folds])),
            "cv_ap_ens": float(np.mean([f["ap_ens"] for f in folds])),
            "cv_ap_min_fold": float(min(f["ap_mean"] for f in folds)),
            "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--spec", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="+", default=None)
    p.add_argument("--data-dir", default=None)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cpu")
    p.add_argument("--folds", type=int, default=len(core.FOLDS))
    a = p.parse_args(argv)
    global DEVICE
    DEVICE = a.device
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    with open(a.spec, encoding="utf-8") as f:
        exps = json.load(f)
    if a.only:
        exps = [e for e in exps if e["name"] in set(a.only)]
    out_path = os.path.join(a.out, "results.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["name"] for l in open(out_path, encoding="utf-8") if l.strip()}
    ds = core.load(a.data_dir, mask_test_labels=True)
    cache: Dict[str, List[core.Period]] = {}
    for e in exps:
        if e["name"] in done:
            print(f"[m6-dev] skip {e['name']} (done)", flush=True)
            continue
        tf = e.get("transform", "standard")
        if tf not in cache:
            cache[tf] = core.fold_periods(ds, tf)[:a.folds]
        r = run_experiment(e, cache[tf])
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        fs = " ".join(f"{x['ap_mean']:.3f}" for x in r["folds"])
        print(f"[m6-dev] {e['name']:40s} CV AP mean={r['cv_ap_mean']:.4f} ens={r['cv_ap_ens']:.4f} "
              f"min={r['cv_ap_min_fold']:.4f} folds=[{fs}] ({r['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
