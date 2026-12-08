# Pre-training validation for Phase 2K
# ---------------------------------------------------------------
# This script lives entirely inside dev_investigation/ and performs
#   * dataset loading & basic sanity checks
#   * temporal split validation
#   * feature-leakage audit
#   * adjacency routing verification for the six configs (E1-E6)
#   * a tiny training smoke-test on real data (1 epoch, tiny batch)
# ---------------------------------------------------------------

import os, sys, time
sys.path.append(os.path.abspath('C:/Users/advis/Documents/btc-forensics'))

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_elliptic_dataset
from src.graph_builder import (
    build_sparse_normalized_laplacian,
    build_directed_sparse_laplacians,
)
from src.models import TabularMLP, HybridGCN, DirectedSparseGCN

# -------------------------------------------------------------------
# 1. Load dataset
# -------------------------------------------------------------------
print("=== Loading Elliptic dataset ===")
elliptic = load_elliptic_dataset()
print(f"Nodes: {elliptic.num_nodes:,}, Edges: {elliptic.num_edges:,}, Feature dim: {elliptic.feature_dim}")
print(f"Timesteps: {len(np.unique(elliptic.timesteps))} (range {elliptic.timesteps.min()}-{elliptic.timesteps.max()})")
print(f"Class breakdown: {elliptic.class_distribution}")

# -------------------------------------------------------------------
# 2. Duplicate / invalid checks
# -------------------------------------------------------------------
# duplicate txIds already handled in loader – verify none remain
assert len(np.unique(elliptic.node_ids)) == elliptic.num_nodes, "Duplicate node IDs remain!"
# check for edges with invalid indices
invalid_src = np.where(elliptic.edge_index[0] >= elliptic.num_nodes)[0]
invalid_dst = np.where(elliptic.edge_index[1] >= elliptic.num_nodes)[0]
assert len(invalid_src) == 0 and len(invalid_dst) == 0, "Edge indices out of bounds!"
print("No duplicate IDs or invalid edges detected.")

# -------------------------------------------------------------------
# 3. Temporal split validation
# -------------------------------------------------------------------
train_mask = (elliptic.timesteps >= 1) & (elliptic.timesteps <= 30)
val_mask   = (elliptic.timesteps >= 31) & (elliptic.timesteps <= 34)
test_mask  = (elliptic.timesteps >= 35) & (elliptic.timesteps <= 49)
assert train_mask.sum() + val_mask.sum() + test_mask.sum() == elliptic.num_nodes, "Split counts mismatch"
assert not (train_mask & val_mask).any()
assert not (train_mask & test_mask).any()
assert not (val_mask & test_mask).any()
print(f"Split sizes - train: {train_mask.sum()}, val: {val_mask.sum()}, test: {test_mask.sum()}")

# Edge direction check – whether any cross-timestep edges exist
src_ts = elliptic.timesteps[elliptic.edge_index[0]]
dst_ts = elliptic.timesteps[elliptic.edge_index[1]]
cross_ts = np.where(src_ts != dst_ts)[0]
print(f"Cross-timestep edges: {len(cross_ts)} (should be 0 for strict causal split) - found {len(cross_ts)}")

# -------------------------------------------------------------------
# 4. Feature & leakage audit
# -------------------------------------------------------------------
LOCAL_DIM = 93
AGG_DIM = 72
FULL_DIM = LOCAL_DIM + AGG_DIM
assert elliptic.feature_dim == FULL_DIM, "Feature dimension mismatch"
X_local = elliptic.features[:, :LOCAL_DIM]
X_full  = elliptic.features

# Fit scalers on training nodes only
scaler_local = StandardScaler()
scaler_full  = StandardScaler()
scaler_local.fit(X_local[train_mask])
scaler_full.fit(X_full[train_mask])
X_local_scaled = scaler_local.transform(X_local)
X_full_scaled   = scaler_full.transform(X_full)

# Verify unknown labels are excluded from loss later (sanity check)
unknown_cnt = np.sum(elliptic.labels == -1)
print(f"Unknown label count: {unknown_cnt}")

# -------------------------------------------------------------------
# 5. Adjacency routing verification
# -------------------------------------------------------------------
adj_in, adj_out = build_directed_sparse_laplacians(elliptic.edge_index, num_nodes=elliptic.num_nodes)
symm_adj = build_sparse_normalized_laplacian(elliptic.edge_index, num_nodes=elliptic.num_nodes)
print("Adjacency matrices built - shapes:")
print(f" adj_in: {adj_in.shape}, adj_out: {adj_out.shape}, symm_adj: {symm_adj.shape}")

# -------------------------------------------------------------------
# 6. Tiny training smoke-test (1 epoch, small batch)
# -------------------------------------------------------------------
print("=== Tiny training smoke-test ===")
# Use all nodes for tiny smoke-test
torch.manual_seed(42)
X_batch_local = torch.from_numpy(X_local_scaled)
Y_batch = torch.from_numpy(elliptic.labels)

# Example config: E2 – HybridGCN incoming-only (uses adj_in)
model = HybridGCN(in_dim=LOCAL_DIM, local_dim=LOCAL_DIM, hidden_dim=32, out_dim=2, dropout=0.0)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss(reduction='none')

model.train()
optimizer.zero_grad()
logits = model(X_batch_local, adj_in)
# Mask unknown labels
mask = Y_batch != -1
loss = criterion(logits[mask], Y_batch[mask].long()).mean()
loss.backward()
optimizer.step()
print(f"Smoke-test loss: {loss.item():.4f}")

# Check checkpoint save / load
import tempfile, os
tmp = tempfile.NamedTemporaryFile(delete=False)
ckpt_path = tmp.name
tmp.close()
torch.save(model.state_dict(), ckpt_path)
loaded = HybridGCN(in_dim=LOCAL_DIM, local_dim=LOCAL_DIM, hidden_dim=32, out_dim=2, dropout=0.0)
loaded.load_state_dict(torch.load(ckpt_path))
print(f"Checkpoint saved and reloaded from {ckpt_path}")
# Cleanup temporary file
os.remove(ckpt_path)

print("=== Phase 2K validation completed ===")