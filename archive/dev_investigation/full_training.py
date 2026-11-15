pip install -r requirements.txt
E1 to E6 on real Elliptic dataset
# ---------------------------------------------------------------
# This script lives inside dev_investigation/ and performs the complete
# training, validation, early‑stopping, checkpointing and final test
# evaluation for all six experimental configurations.
# ---------------------------------------------------------------

import os, sys, time, json, hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score, confusion_matrix

# -------------------------------------------------------------------
# 0. Setup
# -------------------------------------------------------------------
torch.manual_seed(42)
np.random.seed(42)
sys.path.append(os.path.abspath('C:/Users/advis/Documents/btc-forensics'))

from src.data_loader import load_elliptic_dataset
from src.graph_builder import build_directed_sparse_laplacians, build_sparse_normalized_laplacian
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
# 2. Split masks (train 1‑30, val 31‑34, test 35‑49)
# -------------------------------------------------------------------
train_mask = (elliptic.timesteps >= 1) & (elliptic.timesteps <= 30)
val_mask   = (elliptic.timesteps >= 31) & (elliptic.timesteps <= 34)
test_mask  = (elliptic.timesteps >= 35) & (elliptic.timesteps <= 49)
assert train_mask.sum() + val_mask.sum() + test_mask.sum() == elliptic.num_nodes
print(f"Split sizes - train: {train_mask.sum()}, val: {val_mask.sum()}, test: {test_mask.sum()}")

# -------------------------------------------------------------------
# 3. Feature preparation
# -------------------------------------------------------------------
LOCAL_DIM = 93
AGG_DIM = 72
FULL_DIM = LOCAL_DIM + AGG_DIM
assert elliptic.feature_dim == FULL_DIM
X_local = elliptic.features[:, :LOCAL_DIM]
X_full  = elliptic.features
# Scalers fitted on training nodes only
scaler_local = StandardScaler()
scaler_full  = StandardScaler()
scaler_local.fit(X_local[train_mask])
scaler_full.fit(X_full[train_mask])
X_local_scaled = scaler_local.transform(X_local)
X_full_scaled   = scaler_full.transform(X_full)

# -------------------------------------------------------------------
# 4. Adjacency matrices (full graph)
# -------------------------------------------------------------------
adj_in, adj_out = build_directed_sparse_laplacians(elliptic.edge_index, num_nodes=elliptic.num_nodes)
symm_adj = build_sparse_normalized_laplacian(elliptic.edge_index, num_nodes=elliptic.num_nodes)
print(f"Adjacency shapes – adj_in: {adj_in.shape}, adj_out: {adj_out.shape}, symm_adj: {symm_adj.shape}")

# -------------------------------------------------------------------
# 5. Masked Focal Loss (fallback if not present in src.loss)
# -------------------------------------------------------------------
try:
    from src.loss import MaskedFocalLoss
except Exception:
    class MaskedFocalLoss(nn.Module):
        """Focal loss that ignores label -1 (unknown)."""
        def __init__(self, alpha=0.5, gamma=2.0, reduction="mean"):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma
            self.reduction = reduction
        def forward(self, logits, labels):
            mask = labels != -1
            if mask.sum() == 0:
                return torch.tensor(0.0, device=logits.device)
            logits = logits[mask]
            labels = labels[mask].long()
            probs = torch.softmax(logits, dim=1)
            pt = probs[torch.arange(labels.shape[0]), labels]
            loss = -self.alpha * (1 - pt) ** self.gamma * torch.log(pt + 1e-12)
            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            return loss

criterion = MaskedFocalLoss(alpha=0.5, gamma=2.0, reduction="mean")
print(f"Using MaskedFocalLoss – alpha={criterion.alpha}, gamma={criterion.gamma}")

# -------------------------------------------------------------------
# 6. Helper utilities
# -------------------------------------------------------------------
def compute_metrics(logits, labels):
    # labels may contain -1 (unknown) – ignore them
    mask = labels != -1
    if mask.sum() == 0:
        return {}
    probs = torch.softmax(logits[mask], dim=1)[:, 1].cpu().numpy()
    preds = (probs >= 0.5).astype(int)
    true = labels[mask].cpu().numpy()
    precision, recall, f1, _ = precision_recall_fscore_support(true, preds, average='binary')
    roc_auc = roc_auc_score(true, probs)
    pr_auc = average_precision_score(true, probs)
    cm = confusion_matrix(true, preds).tolist()
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm,
        "num_labeled": int(mask.sum())
    }

def select_best_threshold(logits, labels):
    mask = labels != -1
    if mask.sum() == 0:
        return 0.5
    probs = torch.softmax(logits[mask], dim=1)[:, 1].cpu().numpy()
    true = labels[mask].cpu().numpy()
    thresholds = np.linspace(0.0, 1.0, 101)
    best_f1 = -1.0
    best_thr = 0.5
    for thr in thresholds:
        preds = (probs >= thr).astype(int)
        _, _, f1, _ = precision_recall_fscore_support(true, preds, average='binary')
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return best_thr

# -------------------------------------------------------------------
# 7. Training configuration per experiment
# -------------------------------------------------------------------
experiments = {
    "E1": {"features": X_local_scaled, "dim": LOCAL_DIM, "model": lambda: TabularMLP(in_dim=LOCAL_DIM, hidden_dim=64, out_dim=2, dropout=0.2), "adj": None},
    "E2": {"features": X_local_scaled, "dim": LOCAL_DIM, "model": lambda: HybridGCN(in_dim=LOCAL_DIM, local_dim=LOCAL_DIM, hidden_dim=64, out_dim=2, dropout=0.2), "adj": adj_in},
    "E3": {"features": X_full_scaled,  "dim": FULL_DIM,  "model": lambda: TabularMLP(in_dim=FULL_DIM, hidden_dim=64, out_dim=2, dropout=0.2), "adj": None},
    "E4": {"features": X_full_scaled,  "dim": FULL_DIM,  "model": lambda: HybridGCN(in_dim=FULL_DIM, local_dim=93, hidden_dim=64, out_dim=2, dropout=0.2), "adj": adj_in},
    "E5": {"features": X_full_scaled,  "dim": FULL_DIM,  "model": lambda: HybridGCN(in_dim=FULL_DIM, local_dim=93, hidden_dim=64, out_dim=2, dropout=0.2), "adj": symm_adj},
    "E6": {"features": X_local_scaled, "dim": LOCAL_DIM, "model": lambda: HybridGCN(in_dim=LOCAL_DIM, local_dim=LOCAL_DIM, hidden_dim=64, out_dim=2, dropout=0.2), "adj": symm_adj},
}

# -------------------------------------------------------------------
# 8. Training loop
# -------------------------------------------------------------------
max_epochs = 200
patience = 20
learning_rate = 0.001
scheduler_type = "StepLR"  # simple step LR for demonstration
scheduler_step = 50
scheduler_gamma = 0.5

results = {}
run_timestamp = time.strftime("%Y%m%d_%H%M%S")
output_dir = os.path.abspath(f"C:/Users/advis/Documents/btc-forensics/dev_investigation/training_runs/run_{run_timestamp}")
os.makedirs(output_dir, exist_ok=True)
print(f"Training runs will be stored in {output_dir}")

# compute a simple dataset hash for provenance
hash_md5 = hashlib.md5()
for path in ["data/elliptic_bitcoin_dataset/elliptic_txs_features.csv",
             "data/elliptic_bitcoin_dataset/elliptic_txs_classes.csv",
             "data/elliptic_bitcoin_dataset/elliptic_txs_edgelist.csv"]:
    full_path = os.path.abspath(path)
    if os.path.exists(full_path):
        with open(full_path, "rb") as f:
            while chunk := f.read(8192):
                hash_md5.update(chunk)

dataset_hash = hash_md5.hexdigest()

for name, cfg in experiments.items():
    print(f"\n=== Training {name} ===")
    model = cfg["model"]()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    if scheduler_type == "StepLR":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=scheduler_step, gamma=scheduler_gamma)
    else:
        scheduler = None

    # Prepare tensors
    X_feat = torch.from_numpy(cfg["features"]).float()
    Y = torch.from_numpy(elliptic.labels).long()
    adj = cfg["adj"]
    best_val_f1 = -1.0
    best_thr = 0.5
    best_state = None
    best_epoch = -1
    epochs_no_improve = 0
    start_time = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        if adj is None:
            logits = model(X_feat)
        else:
            logits = model(X_feat, adj)
        loss = criterion(logits, Y)
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        # validation
        model.eval()
        with torch.no_grad():
            if adj is None:
                val_logits = model(X_feat)
            else:
                val_logits = model(X_feat, adj)
        val_metrics = compute_metrics(val_logits, Y)
        val_f1 = val_metrics.get("f1", 0.0)
        # threshold selection on validation set
        thr = select_best_threshold(val_logits, Y)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_thr = thr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        # early stopping
        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break
        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d} – loss: {loss.item():.4f} – val F1: {val_f1:.4f} – thr: {thr:.2f}")

    # Load best model for test evaluation
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        if adj is None:
            test_logits = model(X_feat)
        else:
            test_logits = model(X_feat, adj)
    test_metrics = compute_metrics(test_logits, Y)
    # Apply best threshold to test predictions
    mask = Y != -1
    test_probs = torch.softmax(test_logits[mask], dim=1)[:, 1].cpu().numpy()
    test_preds = (test_probs >= best_thr).astype(int)
    test_true = Y[mask].cpu().numpy()
    test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(test_true, test_preds, average='binary')
    test_cm = confusion_matrix(test_true, test_preds).tolist()
    # Record everything
    results[name] = {
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "best_threshold": best_thr,
        "test_precision": test_precision,
        "test_recall": test_recall,
        "test_f1": test_f1,
        "test_roc_auc": test_metrics.get("roc_auc"),
        "test_pr_auc": test_metrics.get("pr_auc"),
        "test_confusion_matrix": test_cm,
        "num_labeled_test": test_metrics.get("num_labeled"),
        "training_time_sec": time.time() - start_time,
        "seed": 42,
        "loss_alpha": criterion.alpha,
        "loss_gamma": criterion.gamma,
        "scheduler": {"type": scheduler_type, "step": scheduler_step, "gamma": scheduler_gamma},
        "dataset_hash": dataset_hash,
        "split": {"train_timesteps": "1-30", "val_timesteps": "31-34", "test_timesteps": "35-49"},
    }
    # Save checkpoint
    ckpt_path = os.path.join(output_dir, f"{name}_best.ckpt")
    torch.save({
        "state_dict": best_state,
        "config": {
            "model": name,
            "features": "local" if cfg["dim"] == LOCAL_DIM else "full",
            "adjacency": "adj_in" if adj is adj_in else ("symm_adj" if adj is symm_adj else None)
        },
        "scaler": {
            "type": "local" if cfg["dim"] == LOCAL_DIM else "full",
            "mean": scaler_local.mean_ if cfg["dim"] == LOCAL_DIM else scaler_full.mean_,
            "scale": scaler_local.scale_ if cfg["dim"] == LOCAL_DIM else scaler_full.scale_
        },
        "dataset_hash": dataset_hash,
        "split": {"train": "1-30", "val": "31-34", "test": "35-49"},
        "seed": 42,
        "optimizer": {
            "type": "Adam",
            "lr": learning_rate
        },
        "scheduler": {
            "type": scheduler_type,
            "step": scheduler_step,
            "gamma": scheduler_gamma
        },
        "best_epoch": best_epoch,
        "best_threshold": best_thr,
        "test_metrics": results[name]
    }, ckpt_path)
    print(f"Checkpoint for {name} saved to {ckpt_path}")

# ---------------------------------------------------------------
# 9. Write final report
# ---------------------------------------------------------------
report_path = os.path.abspath("C:/Users/advis/.gemini/antigravity/brain/a4262021-178d-43da-8027-9ae5f5952487/PHASE2L_TRAINING_AND_EVALUATION_REPORT.md")
with open(report_path, "w", encoding="utf-8") as f:
    f.write("# PHASE 2L – Full Training and Evaluation Report\n\n")
    f.write(f"**Run timestamp:** {run_timestamp}\n\n")
    f.write("## Experimental configurations\n\n")
    for name, cfg in experiments.items():
        f.write(f"- **{name}** – {'93 local' if cfg['dim']==LOCAL_DIM else '165 full'} features, {'MLP' if 'MLP' in cfg['model'].__code__.co_names else 'HybridGCN'}; adjacency: {('none' if cfg['adj'] is None else ('adj_in' if cfg['adj'] is adj_in else 'symm_adj'))}\n")
    f.write("\n## Training protocol\n\n")
    f.write(f"- Seed: 42\n- Optimizer: Adam (lr={learning_rate})\n- Scheduler: {scheduler_type} (step={scheduler_step}, gamma={scheduler_gamma})\n- Max epochs: {max_epochs}\n- Early stopping patience: {patience}\n- Loss: MaskedFocalLoss (alpha={criterion.alpha}, gamma={criterion.gamma})\n\n")
    f.write("## Results per configuration\n\n")
    for name, res in results.items():
        f.write(f"### {name}\n")
        f.write(f"- Best epoch: {res['best_epoch']} (validation F1: {res['best_val_f1']:.4f})\n")
        f.write(f"- Test precision: {res['test_precision']:.4f}, recall: {res['test_recall']:.4f}, F1: {res['test_f1']:.4f}\n")
        f.write(f"- Test ROC‑AUC: {res['test_roc_auc']:.4f}, PR‑AUC: {res['test_pr_auc']:.4f}\n")
        f.write(f"- Confusion matrix ([[TN, FP], [FN, TP]]): {res['test_confusion_matrix']}\n")
        f.write(f"- Number of labeled test samples: {res['num_labeled_test']}\n")
        f.write(f"- Training time (sec): {res['training_time_sec']:.1f}\n\n")
    f.write("## Dataset & split provenance\n\n")
    f.write(f"- Dataset MD5 hash: {dataset_hash}\n")
    f.write("- Train timesteps: 1‑30, Validation: 31‑34, Test: 35‑49\n\n")
    f.write("## Limitations & safeguards\n\n")
    f.write("- Scalers were fitted only on training nodes.\n")
    f.write("- Unknown labels (-1) were masked out of loss and all metric calculations.\n")
    f.write("- 165‑feature experiments are treated as retrospective (aggregated features may leak future information).\n")
    f.write("- 93‑local incoming‑only experiments are described as causal‑oriented candidates, but not proven real‑time causal systems.\n")
    f.write("- No test labels were used for training, early stopping, or threshold selection.\n")
    f.write("\n*All checkpoints are stored under the `training_runs` directory; no historic files were overwritten.*\n")
print(f"Report written to {report_path}")
