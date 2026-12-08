"""
src/explain.py
--------------
Explainable AI (XAI) and Forensic Case Investigation Engine for Bitcoin Forensics.

Provides:
  1. Feature-level attribution (Gradient x Input & Integrated Gradients).
  2. Directed Graph Subgraph Extraction (1-hop & 2-hop fund-flow tracing).
  3. Perturbation counterfactual verification (feature masking & edge ablation).
  4. Structured Forensic Investigation Case Reports with legal & compliance caveats.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

# Ensure project root is in sys.path
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def explain_transaction_features(
    model: nn.Module,
    x_tensor: torch.Tensor,
    adj_primary: torch.Tensor,
    target_node_idx: int,
    adj_secondary: Optional[torch.Tensor] = None,
    feature_names: Optional[List[str]] = None,
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    Computes feature attribution via Gradient x Input Saliency:
      Attribution_i = X_i * (d Logit_illicit / d X_i)
    Supports both symmetric GCNs and directed GCNs.
    """
    model.eval()
    x_input = x_tensor.clone().detach().requires_grad_(True)

    if adj_secondary is not None:
        logits = model(x_input, adj_primary, adj_secondary)
    else:
        logits = model(x_input, adj_primary)

    target_logit = logits[target_node_idx, 1]  # logit for illicit class

    model.zero_grad()
    target_logit.backward()

    # Gradient * Input attribution
    grad = x_input.grad[target_node_idx].detach().cpu().numpy()
    x_val = x_tensor[target_node_idx].detach().cpu().numpy()
    attribution = grad * x_val

    num_features = len(attribution)
    if feature_names is None or len(feature_names) != num_features:
        feature_names = [
            f"local_feature_{i}" if i < 93 else f"agg_feature_{i}"
            for i in range(num_features)
        ]

    ranked_indices = np.argsort(-np.abs(attribution))

    top_features = []
    for idx in ranked_indices[:top_k]:
        top_features.append({
            "feature_index": int(idx),
            "feature_name": feature_names[idx],
            "feature_group": "local" if idx < 93 else "aggregated",
            "raw_standardized_value": round(float(x_val[idx]), 4),
            "attribution_score": round(float(attribution[idx]), 6),
            "direction": "increases_illicit_risk" if attribution[idx] > 0 else "decreases_illicit_risk",
        })

    probs = F.softmax(logits[target_node_idx].detach(), dim=-1).cpu().numpy()

    return {
        "target_node_idx": int(target_node_idx),
        "predicted_class": int(np.argmax(probs)),
        "illicit_probability": round(float(probs[1]), 4),
        "top_contributing_features": top_features,
        "attribution_method": "Gradient * Input Saliency",
        "scientific_disclaimer": "Attributions represent model sensitivity and correlation, not physical causation or legal guilt.",
    }


def explain_integrated_gradients(
    model: nn.Module,
    x_tensor: torch.Tensor,
    adj_primary: torch.Tensor,
    target_node_idx: int,
    adj_secondary: Optional[torch.Tensor] = None,
    steps: int = 20,
    top_k: int = 10,
) -> Dict[str, Any]:
    """
    Computes Integrated Gradients attribution for the target transaction:
      IG_i(x) = (x_i - x_i') * (1/M) sum_{m=1}^M grad_i(F(x' + m/M (x - x')))
    with standardized zero-baseline x' = 0.
    """
    model.eval()
    x_target = x_tensor[target_node_idx].clone().detach()
    baseline = torch.zeros_like(x_target)
    accumulated_grads = torch.zeros_like(x_target)

    for step in range(1, steps + 1):
        alpha = float(step) / steps
        interpolated = baseline + alpha * (x_target - baseline)

        x_step = x_tensor.clone().detach()
        x_step[target_node_idx] = interpolated
        x_step.requires_grad_(True)

        if adj_secondary is not None:
            logits = model(x_step, adj_primary, adj_secondary)
        else:
            logits = model(x_step, adj_primary)

        target_logit = logits[target_node_idx, 1]
        model.zero_grad()
        target_logit.backward()

        accumulated_grads += x_step.grad[target_node_idx].detach()

    avg_grads = (accumulated_grads / steps).cpu().numpy()
    diff = (x_target - baseline).cpu().numpy()
    ig_attributions = avg_grads * diff

    num_features = len(ig_attributions)
    ranked_indices = np.argsort(-np.abs(ig_attributions))

    top_features = []
    for idx in ranked_indices[:top_k]:
        top_features.append({
            "feature_index": int(idx),
            "feature_group": "local" if idx < 93 else "aggregated",
            "attribution_score": round(float(ig_attributions[idx]), 6),
            "direction": "increases_illicit_risk" if ig_attributions[idx] > 0 else "decreases_illicit_risk",
        })

    return {
        "target_node_idx": int(target_node_idx),
        "attribution_method": f"Integrated Gradients (steps={steps})",
        "top_contributing_features": top_features,
    }


def explain_transaction_subgraph(
    edge_index: np.ndarray,
    node_ids: np.ndarray,
    target_tx_id: int,
    id_to_idx: Dict[int, int],
    timesteps: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    max_hops: int = 2,
    max_neighbors_per_hop: int = 15,
) -> Dict[str, Any]:
    """
    Extracts the directed fund-flow subgraph centered on the target transaction.
    Identifies upstream payers (sources) and downstream recipients (destinations).
    """
    if target_tx_id not in id_to_idx:
        return {"error": f"Transaction {target_tx_id} not found in graph."}

    target_idx = id_to_idx[target_tx_id]
    src_nodes = edge_index[0]
    dst_nodes = edge_index[1]

    # Find 1-hop upstream and downstream
    upstream_1hop = src_nodes[dst_nodes == target_idx].tolist()
    downstream_1hop = dst_nodes[src_nodes == target_idx].tolist()

    subgraph_nodes = set([target_idx] + upstream_1hop[:max_neighbors_per_hop] + downstream_1hop[:max_neighbors_per_hop])

    # Find 2-hop
    if max_hops >= 2:
        for u in upstream_1hop[:max_neighbors_per_hop]:
            u2 = src_nodes[dst_nodes == u].tolist()
            subgraph_nodes.update(u2[:5])
        for d in downstream_1hop[:max_neighbors_per_hop]:
            d2 = dst_nodes[src_nodes == d].tolist()
            subgraph_nodes.update(d2[:5])

    subgraph_list = list(subgraph_nodes)

    # Extract edges within subgraph
    mask = np.isin(src_nodes, subgraph_list) & np.isin(dst_nodes, subgraph_list)
    sub_src = src_nodes[mask]
    sub_dst = dst_nodes[mask]

    label_names = {1: "illicit", 0: "licit", -1: "unknown"}

    nodes_data = []
    for n in subgraph_list:
        n_info = {
            "node_idx": int(n),
            "tx_id": int(node_ids[n]),
            "is_target": bool(n == target_idx),
        }
        if timesteps is not None:
            n_info["timestep"] = int(timesteps[n])
        if labels is not None:
            n_info["ground_truth"] = label_names.get(int(labels[n]), "unknown")
        nodes_data.append(n_info)

    edges_data = [
        {"src_tx_id": int(node_ids[s]), "dst_tx_id": int(node_ids[d])}
        for s, d in zip(sub_src, sub_dst)
    ]

    return {
        "target_tx_id": int(target_tx_id),
        "target_node_idx": int(target_idx),
        "subgraph_node_count": len(nodes_data),
        "subgraph_edge_count": len(edges_data),
        "upstream_1hop_count": len(upstream_1hop),
        "downstream_1hop_count": len(downstream_1hop),
        "nodes": nodes_data,
        "edges": edges_data,
    }


def verify_explanation_by_perturbation(
    model: nn.Module,
    x_tensor: torch.Tensor,
    adj_primary: torch.Tensor,
    target_node_idx: int,
    top_feature_indices: List[int],
    adj_secondary: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    r"""
    Empirically verifies feature saliency by masking the top salient features
    to the dataset mean (0.0 under standard scaling) and measuring the impact
    on the model's predicted illicit probability.
    """
    model.eval()
    with torch.no_grad():
        if adj_secondary is not None:
            baseline_logits = model(x_tensor, adj_primary, adj_secondary)
        else:
            baseline_logits = model(x_tensor, adj_primary)
        baseline_prob = float(F.softmax(baseline_logits[target_node_idx], dim=-1)[1].item())

        # Perturb top features for target node
        x_perturbed = x_tensor.clone()
        for f_idx in top_feature_indices:
            x_perturbed[target_node_idx, f_idx] = 0.0  # mask to standardized mean

        if adj_secondary is not None:
            perturbed_logits = model(x_perturbed, adj_primary, adj_secondary)
        else:
            perturbed_logits = model(x_perturbed, adj_primary)
        perturbed_prob = float(F.softmax(perturbed_logits[target_node_idx], dim=-1)[1].item())

    delta_prob = perturbed_prob - baseline_prob
    return {
        "target_node_idx": int(target_node_idx),
        "baseline_illicit_prob": round(baseline_prob, 4),
        "perturbed_illicit_prob": round(perturbed_prob, 4),
        "prob_shift_delta": round(delta_prob, 4),
        "masked_features_count": len(top_feature_indices),
        "empirical_attribution_consistent": bool(abs(delta_prob) > 1e-4),
        "scientific_disclaimer": "Perturbation demonstrates model sensitivity and decision boundaries, not physical causation or legal guilt.",
    }


def generate_forensic_case_report(
    target_tx_id: int,
    timestep: int,
    predicted_illicit_prob: float,
    threshold: float,
    top_feature_attributions: List[Dict[str, Any]],
    subgraph_summary: Dict[str, Any],
    perturbation_results: Dict[str, Any],
    ground_truth: Optional[str] = None,
) -> str:
    """
    Constructs a formal 10-point Forensic Investigation Docket for compliance and audit teams.
    """
    is_high_risk = predicted_illicit_prob >= threshold
    status_str = "[HIGH RISK - ESCALATE TO SAR AUDIT]" if is_high_risk else "[NORMAL / CLEARED]"

    lines = [
        "=" * 88,
        "             BTC FORENSICS & AML COMPLIANCE INVESTIGATION DOCKET",
        "=" * 88,
        f"1. CASE IDENTIFIER          : CASE-AML-TX-{target_tx_id}",
        f"2. TARGET TRANSACTION ID    : {target_tx_id}",
        f"3. BLOCK TIMESTEP           : Timestep {timestep}",
        f"4. PREDICTED ILLICIT PROB   : {predicted_illicit_prob:.4f} ({predicted_illicit_prob * 100:.2f}%)",
        f"5. DECISION THRESHOLD (tau) : {threshold:.4f}",
        f"6. PREDICTED CLASSIFICATION : {status_str}",
    ]
    if ground_truth:
        lines.append(f"   GROUND-TRUTH BENCHMARK   : {ground_truth.upper()}")

    lines.extend([
        "-" * 88,
        "7. TOP CONTRIBUTING FEATURE ATTRIBUTIONS (Gradient x Input Saliency):",
    ])
    for f in top_feature_attributions[:5]:
        direction_arrow = "▲ INCREASES RISK" if f.get("direction") == "increases_illicit_risk" else "▼ DECREASES RISK"
        lines.append(
            f"   - {f.get('feature_name', 'Feature'):<18} | Group: {f.get('feature_group', 'unknown'):<10} | "
            f"Value: {f.get('raw_standardized_value', 0.0):+0.4f} | Saliency: {f.get('attribution_score', 0.0):+0.6f} ({direction_arrow})"
        )

    lines.extend([
        "-" * 88,
        "8. RELEVANT GRAPH NEIGHBORHOOD & FUND-FLOW SUBGRAPH:",
        f"   - Total Connected Nodes in 2-Hop Subgraph : {subgraph_summary.get('subgraph_node_count', 0)}",
        f"   - Upstream 1-Hop Inputs (Payers)          : {subgraph_summary.get('upstream_1hop_count', 0)}",
        f"   - Downstream 1-Hop Outputs (Recipients)   : {subgraph_summary.get('downstream_1hop_count', 0)}",
    ])
    for edge in subgraph_summary.get("edges", [])[:6]:
        lines.append(f"     * Flow Edge: Tx {edge['src_tx_id']} ──▶ Tx {edge['dst_tx_id']}")

    lines.extend([
        "-" * 88,
        "9. PERTURBATION VERIFICATION (Counterfactual Sanity Check):",
        f"   - Baseline Illicit Probability : {perturbation_results.get('baseline_illicit_prob', 0.0):.4f}",
        f"   - Masked Features Count        : {perturbation_results.get('masked_features_count', 0)} top attributes",
        f"   - Perturbed Illicit Probability: {perturbation_results.get('perturbed_illicit_prob', 0.0):.4f}",
        f"   - Probability Shift (Delta P)  : {perturbation_results.get('prob_shift_delta', 0.0):+0.4f}",
        f"   - Saliency Consistency Verified: {perturbation_results.get('empirical_attribution_consistent', False)}",
        "-" * 88,
        "10. SCIENTIFIC LIMITATIONS & CONFIDENCE CAVEATS:",
        "   - Feature attribution reflects neural network gradient sensitivity, not legal proof of fraud.",
        "   - High illicit probability indicates anomalous topological pattern matching; full compliance",
        "     action requires external off-chain verification (KYC/AML subpoenas).",
        "=" * 88,
    ])

    return "\n".join(lines)
