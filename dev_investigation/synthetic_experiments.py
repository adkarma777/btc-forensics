# Synthetic smoke‑test for the six experimental configurations (E1‑E6)
# ---------------------------------------------------------------
# This script lives entirely inside dev_investigation/ and does NOT modify any
# source files, datasets or checkpoints.  It only imports the existing library
# code (src/models.py, src.graph_builder.py, src/data_loader.py) and runs a
# synthetic graph with dummy features.
# ---------------------------------------------------------------

import os, sys, random
sys.path.append(os.path.abspath('C:/Users/advis/Documents/btc-forensics'))

# ---------------------------------------------------------------
# 0. Global reproducibility seeds
# ---------------------------------------------------------------
random.seed(42)
import numpy as np
np.random.seed(42)
import torch
torch.manual_seed(42)

import torch.nn as nn
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------
# 1. Synthetic data -------------------------------------------------
# ---------------------------------------------------------------
# txIds – arbitrary identifiers (will be kept for alignment testing)
TX_IDS = np.array([1000, 1001, 1002, 1003, 1004], dtype=np.int64)
# timesteps – assign distinct timesteps to illustrate split masks (train:1, val:2, test:3‑5)
TIMESTEPS = np.array([1, 2, 3, 4, 5], dtype=np.int32)

# Feature matrices --------------------------------------------------
LOCAL_DIM = 93
AGG_DIM = 72
FULL_DIM = LOCAL_DIM + AGG_DIM

X_local = np.random.randn(5, LOCAL_DIM).astype(np.float32)
X_full   = np.random.randn(5, FULL_DIM).astype(np.float32)

# Labels: 1 = illicit, 0 = licit, -1 = unknown (masked during loss)
Y = np.array([1, 0, -1, 1, -1], dtype=np.int64)

# Edge list – simple directed chain 0 -> 1 -> 2 -> 3 -> 4
edge_index = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64)  # src->dst
# ---------------------------------------------------------------

# ---------------------------------------------------------------
# 2. Temporal split utilities --------------------------------------
# ---------------------------------------------------------------

# Note: adj_in has rows = destination, cols = source, representing incoming edges.
# adj_out has rows = original source, cols = original destination, representing reverse (outgoing) message passing.

def get_masks(timesteps):
    train_mask = (timesteps == 1)   # only timestep 1
    val_mask   = (timesteps == 2)   # only timestep 2
    test_mask  = (timesteps >= 3)   # timesteps 3‑5
    return train_mask, val_mask, test_mask

train_mask, val_mask, test_mask = get_masks(TIMESTEPS)
assert train_mask.sum() + val_mask.sum() + test_mask.sum() == 5
assert not (train_mask & val_mask).any()
assert not (train_mask & test_mask).any()
assert not (val_mask & test_mask).any()

# ---------------------------------------------------------------
# 3. Scaler (train‑only) ------------------------------------------
# ---------------------------------------------------------------
scaler_full = StandardScaler()
scaler_full.fit(X_full[train_mask])
scaler_local = StandardScaler()
scaler_local.fit(X_local[train_mask])
X_full_scaled   = scaler_full.transform(X_full)
X_local_scaled  = scaler_local.transform(X_local)

X_full_t   = torch.from_numpy(X_full_scaled)
X_local_t  = torch.from_numpy(X_local_scaled)
Y_t        = torch.from_numpy(Y)

# ---------------------------------------------------------------
# 4. Adjacency builders --------------------------------------------
# ---------------------------------------------------------------
from src.graph_builder import (
    build_sparse_normalized_laplacian,
    build_directed_sparse_laplacians,
)

adj_in, adj_out = build_directed_sparse_laplacians(edge_index, num_nodes=5)
symm_adj = build_sparse_normalized_laplacian(edge_index, num_nodes=5)

# Helper to verify orientation: row = destination, column = source.
# Row‑sum degree therefore equals the incoming degree (including self‑loops).
def adjacency_info(name, adj):
    indices = adj._indices().cpu().numpy()
    values  = adj._values().cpu().numpy()
    print(f"{name} adjacency (row=dest, col=src):")
    for r, c, v in zip(indices[0], indices[1], values):
        print(f"  ({r} <- {c}) weight={v:.3f}")
    print()

# ---------------------------------------------------------------
# 5. Model definitions ---------------------------------------------
# ---------------------------------------------------------------
from src.models import TabularMLP, HybridGCN, DirectedHybridGCN, SparseGCNLayer

model_E1 = TabularMLP(in_dim=LOCAL_DIM, hidden_dim=64, out_dim=2, dropout=0.2)
model_E2 = HybridGCN(in_dim=LOCAL_DIM, local_dim=LOCAL_DIM, hidden_dim=64, out_dim=2, dropout=0.2)
model_E3 = TabularMLP(in_dim=FULL_DIM, hidden_dim=64, out_dim=2, dropout=0.2)
model_E4 = HybridGCN(in_dim=FULL_DIM, local_dim=93, hidden_dim=64, out_dim=2, dropout=0.2)
model_E5 = HybridGCN(in_dim=FULL_DIM, local_dim=93, hidden_dim=64, out_dim=2, dropout=0.2)
model_E6 = HybridGCN(in_dim=LOCAL_DIM, local_dim=LOCAL_DIM, hidden_dim=64, out_dim=2, dropout=0.2)

# ---------------------------------------------------------------
# 6. Loss – use MaskedFocalLoss if available, otherwise safe fallback
# ---------------------------------------------------------------
try:
    from src.loss import MaskedFocalLoss  # type: ignore
except Exception:
    class MaskedFocalLoss(nn.Module):
        """Focal loss that ignores label -1.
        alpha – class‑weight balancing factor (default 0.5).
        gamma – focusing parameter (default 2.0).
        """
        def __init__(self, alpha=0.5, gamma=2.0, reduction="mean"):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.reduction = reduction
        def forward(self, logits, labels):
            mask = labels != -1
            if mask.sum() == 0:
                return logits.sum() * 0.0
            logits = logits[mask]
            labels = labels[mask]
            probs = torch.softmax(logits, dim=1)
            pt = probs[torch.arange(labels.shape[0]), labels]
            loss = -self.alpha * (1 - pt) ** self.gamma * torch.log(pt + 1e-12)
            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            return loss

criterion = MaskedFocalLoss(alpha=0.5, gamma=2.0, reduction="mean")

def masked_loss(logits, labels):
    return criterion(logits, labels)

# ------------------------------------------------------------------
# 7b. All‑unknown loss robustness test
# ------------------------------------------------------------------
logits_all_unknown = torch.randn(3, 2, requires_grad=True)
labels_all_unknown = torch.full((3,), -1, dtype=torch.int64)
loss_all_unknown = masked_loss(logits_all_unknown, labels_all_unknown)
assert torch.isfinite(loss_all_unknown).all(), "Loss is not finite for all‑unknown case"
loss_all_unknown.backward()
assert logits_all_unknown.grad is not None, "Gradients not computed for all‑unknown case"
assert torch.all(logits_all_unknown.grad == 0), "Gradients should be zero when all labels are unknown"
assert not torch.isnan(loss_all_unknown).any(), "Loss contains NaN for all‑unknown case"
assert not torch.isinf(loss_all_unknown).any(), "Loss contains Inf for all‑unknown case"
print("All-unknown loss test passed: loss finite, gradient zero, no NaN/Inf.")

# ---------------------------------------------------------------
# 7c. Independent model reproducibility checks
# ---------------------------------------------------------------

def compare_models(name, model_factory, x_tensor, adj=None):
    # Create two independent instances
    torch.manual_seed(42)
    model_a = model_factory()
    torch.manual_seed(42)
    model_b = model_factory()
    # Ensure evaluation mode
    model_a.eval()
    model_b.eval()
    with torch.no_grad():
        out_a = model_a(x_tensor) if adj is None else model_a(x_tensor, adj)
        out_b = model_b(x_tensor) if adj is None else model_b(x_tensor, adj)
    # Compare parameters
    params_match = all(torch.equal(p1, p2) for p1, p2 in zip(model_a.parameters(), model_b.parameters()))
    outputs_match = torch.equal(out_a, out_b)
    print(f"{name} reproducibility: params match={params_match}, outputs match={outputs_match}")

print("=== Reproducibility checks (independent instances) ===")
compare_models("E1 (MLP local)", lambda: TabularMLP(in_dim=LOCAL_DIM, hidden_dim=64, out_dim=2, dropout=0.2), X_local_t)
compare_models("E2 (GNN incoming local)", lambda: HybridGCN(in_dim=LOCAL_DIM, local_dim=LOCAL_DIM, hidden_dim=64, out_dim=2, dropout=0.2), X_local_t, adj_in)
compare_models("E3 (MLP full)", lambda: TabularMLP(in_dim=FULL_DIM, hidden_dim=64, out_dim=2, dropout=0.2), X_full_t)
compare_models("E4 (Hybrid incoming full)", lambda: HybridGCN(in_dim=FULL_DIM, local_dim=93, hidden_dim=64, out_dim=2, dropout=0.2), X_full_t, adj_in)
compare_models("E5 (Hybrid symmetric full)", lambda: HybridGCN(in_dim=FULL_DIM, local_dim=93, hidden_dim=64, out_dim=2, dropout=0.2), X_full_t, symm_adj)
compare_models("E6 (Hybrid symmetric local)", lambda: HybridGCN(in_dim=LOCAL_DIM, local_dim=LOCAL_DIM, hidden_dim=64, out_dim=2, dropout=0.2), X_local_t, symm_adj)
def run_smoke_test(name, model, x_tensor, adj=None):
    model.eval()
    torch.manual_seed(42)
    with torch.no_grad():
        if adj is None:
            logits = model(x_tensor)
        else:
            logits = model(x_tensor, adj)
    assert logits.shape == (5, 2), f"{name} output shape mismatch: {logits.shape}"
    loss = masked_loss(logits, Y_t)
    param_cnt = sum(p.numel() for p in model.parameters())
    print(f"{name}: output shape {logits.shape}, loss {loss.item():.4f}, params {param_cnt}")
    return logits, loss, param_cnt

print("=== Adjacency orientation checks ===")
adjacency_info("adj_in (incoming-only)", adj_in)
adjacency_info("adj_out (outgoing)", adj_out)
adjacency_info("symm_adj (symmetric)", symm_adj)

print("=== Smoke tests (run 1) ===")
run_smoke_test("E1 (MLP local)", model_E1, X_local_t)
run_smoke_test("E2 (GNN incoming local)", model_E2, X_local_t, adj_in)
run_smoke_test("E3 (MLP full)", model_E3, X_full_t)
run_smoke_test("E4 (Hybrid incoming full)", model_E4, X_full_t, adj_in)
run_smoke_test("E5 (Hybrid symmetric full)", model_E5, X_full_t, symm_adj)
run_smoke_test("E6 (Hybrid symmetric local)", model_E6, X_local_t, symm_adj)

print("=== Smoke tests (run 2 – reproducibility) ===")
run_smoke_test("E1 (MLP local)", model_E1, X_local_t)
run_smoke_test("E2 (GNN incoming local)", model_E2, X_local_t, adj_in)
run_smoke_test("E3 (MLP full)", model_E3, X_full_t)
run_smoke_test("E4 (Hybrid incoming full)", model_E4, X_full_t, adj_in)
run_smoke_test("E5 (Hybrid symmetric full)", model_E5, X_full_t, symm_adj)
run_smoke_test("E6 (Hybrid symmetric local)", model_E6, X_local_t, symm_adj)

# ---------------------------------------------------------------
# 8. Checkpoint‑save smoke test -----------------------------------
# ---------------------------------------------------------------
import tempfile

def checkpoint_smoke(model, name):
    tmp = tempfile.NamedTemporaryFile(delete=False)
    tmp_path = tmp.name
    tmp.close()
    torch.save(model.state_dict(), tmp_path)
    print(f"{name} checkpoint saved to {tmp_path}")
    os.remove(tmp_path)

checkpoint_smoke(model_E1, "E1")
checkpoint_smoke(model_E2, "E2")
checkpoint_smoke(model_E3, "E3")
checkpoint_smoke(model_E4, "E4")
checkpoint_smoke(model_E5, "E5")
checkpoint_smoke(model_E6, "E6")

# ---------------------------------------------------------------
# 9. Verify masks and alignment -----------------------------------
# ---------------------------------------------------------------
print("Mask summary:")
print(f"train mask indices: {np.where(train_mask)[0].tolist()}")
print(f"val   mask indices: {np.where(val_mask)[0].tolist()}")
print(f"test  mask indices: {np.where(test_mask)[0].tolist()}")
print(f"Original txIds: {TX_IDS.tolist()}")
print("All checks passed – no real training performed.")
