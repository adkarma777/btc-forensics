"""Generate mode_a_elliptic/configs/m7_selected_configs.json: every M7 configuration is a pre-registered,
single-factor change of the M6-locked T2G (no tuning, no dev results involved).

  python mode_a_elliptic/m7/make_lock.py   (run from the repository root)
"""
import copy
import hashlib
import json

PRE = "mode_a_elliptic/configs/m7_preregistration.yaml"
M6_LOCK = "mode_a_elliptic/configs/m6_selected_configs.json"
FUNCTIONAL = ("kind", "tree", "transform", "flags", "hp", "recipe", "tree_kw")


def functional(spec):
    return {k: copy.deepcopy(spec[k]) for k in FUNCTIONAL if k in spec}


m6 = json.load(open(M6_LOCK, encoding="utf-8"))["configs"]
t2g = functional(m6["M6_T2G"])
assert t2g["kind"] == "tree2gnn" and t2g["recipe"].get("residual") is True
cfgs = {
    "T2G": t2g,
    "T2G_NoGraph": dict(copy.deepcopy(t2g), flags=dict(t2g["flags"], propagation="none", multiscale="off")),
    "T2G_ShuffledEdges": dict(copy.deepcopy(t2g), edges="shuffled"),
    "T2G_Naive": dict(copy.deepcopy(t2g), scores="naive"),
    "T2G_PermutedLabels": dict(copy.deepcopy(t2g), labels="permuted"),
    "TreeCalib": {"kind": "treecalib", "tree": t2g["tree"], "transform": t2g["transform"], "tree_kw": copy.deepcopy(t2g["tree_kw"])},
    "HGB_T2Gtree": {"kind": "tree", "tree": t2g["tree"], "transform": t2g["transform"], "tree_kw": copy.deepcopy(t2g["tree_kw"])},
    "HGB_M6": functional(m6["M6_HGB"]),
    "RF-165": {"kind": "rf", "transform": "standard"},
}
lock = {"preregistration_sha256": hashlib.sha256(open(PRE, "rb").read()).hexdigest(),
        "source_lock": M6_LOCK, "source_lock_sha256": hashlib.sha256(open(M6_LOCK, "rb").read()).hexdigest(),
        "test_overrides_used": False, "configs": cfgs}
json.dump(lock, open("mode_a_elliptic/configs/m7_selected_configs.json", "w", encoding="utf-8"), indent=2)
for k, v in cfgs.items():
    print(k, json.dumps(v)[:150])
