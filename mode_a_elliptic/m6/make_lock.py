"""Generate mode_a_elliptic/configs/m6_selected_configs.json from the M6 dev results by the pre-registered selection rules.

  python mode_a_elliptic/m6/make_lock.py   (run from the repository root)
"""
import glob, hashlib, json, os
PRE = "mode_a_elliptic/configs/m6_preregistration.yaml"
rows = []
for p in sorted(glob.glob("outputs/mode_a/kaggle_m6/returned/*/m6_dev/results.jsonl")):
    for l in open(p, encoding="utf-8"):
        if l.strip():
            r = json.loads(l); r["run"] = os.path.basename(os.path.dirname(os.path.dirname(p))); rows.append(r)
names = [r["name"] for r in rows]; assert len(names) == len(set(names)) == 144, len(rows)
kind = lambda r: r["spec"].get("kind", "gnn")
key = lambda r: (-r["cv_ap_mean"], -r["cv_ap_min_fold"])
def best(f): return sorted([r for r in rows if f(r)], key=key)[0]
by = {r["name"]: r for r in rows}
pick = {
    "M6_Graph": best(lambda r: kind(r) == "gnn" and r["spec"]["flags"]["propagation"] != "none"),
    "M6_NoGraph": best(lambda r: kind(r) == "gnn" and r["spec"]["flags"]["propagation"] == "none"),
    "M6_V0": by["V0_standard_base"], "M6_HGB": by["HGB165_standard"],
    "M6_T2G": best(lambda r: kind(r) == "tree2gnn"),
}
cfgs = {}
for k, r in pick.items():
    s = {x: v for x, v in r["spec"].items() if x not in ("name", "seeds")}
    s.setdefault("kind", "gnn")
    s.update(dev_name=r["name"], dev_run=r["run"], dev_seeds=r["spec"].get("seeds"), cv_ap_mean=r["cv_ap_mean"],
             cv_ap_ens=r["cv_ap_ens"], cv_ap_min_fold=r["cv_ap_min_fold"], cv_ap_folds=[f["ap_mean"] for f in r["folds"]])
    cfgs[k] = s
lock = {"preregistration_sha256": hashlib.sha256(open(PRE, "rb").read()).hexdigest(),
        "dev_results": "outputs/mode_a/kaggle_m6/returned/*/m6_dev/results.jsonl", "n_configs_screened": len(rows),
        "dev_results_sha256": {r: hashlib.sha256(open(f"outputs/mode_a/kaggle_m6/returned/{r}/m6_dev/results.jsonl", "rb").read()).hexdigest()
                               for r in sorted({x["run"] for x in rows})},
        "selection_metric": "cv_ap_mean", "test_overrides_used": False, "configs": cfgs}
json.dump(lock, open("mode_a_elliptic/configs/m6_selected_configs.json", "w", encoding="utf-8"), indent=2)
for k, s in cfgs.items(): print(f"{k:11s} <- {s['dev_name']:24s} CV AP {s['cv_ap_mean']:.4f} (ens {s['cv_ap_ens']:.4f}, min fold {s['cv_ap_min_fold']:.4f})")
