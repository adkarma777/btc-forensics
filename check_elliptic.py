import os
import pandas as pd
import numpy as np

data_dir = r"data/elliptic"
feat_path = os.path.join(data_dir, "elliptic_txs_features.csv")
class_path = os.path.join(data_dir, "elliptic_txs_classes.csv")
edge_path = os.path.join(data_dir, "elliptic_txs_edgelist.csv")

print("=== 1. FILE EXISTENCE & SIZES ===")
for p in [feat_path, class_path, edge_path]:
    if os.path.exists(p):
        print(f"{os.path.basename(p)}: {os.path.getsize(p):,} bytes")
    else:
        print(f"{os.path.basename(p)}: MISSING")

print("\n=== 2. CLASSES FILE AUDIT ===")
df_classes = pd.read_csv(class_path)
print(f"Shape: {df_classes.shape}")
print(f"Columns: {list(df_classes.columns)}")
print("Class Value Counts:")
print(df_classes['class'].value_counts(dropna=False))
print(f"Unique txIds in classes: {df_classes['txId'].nunique()}")
print(f"Duplicate txIds in classes: {df_classes['txId'].duplicated().sum()}")

print("\n=== 3. FEATURES FILE AUDIT ===")
with open(feat_path, "r") as f:
    first_line = f.readline().strip().split(",")
print(f"First line items count: {len(first_line)}")
print(f"First 5 values of line 1: {first_line[:5]}")

df_feat = pd.read_csv(feat_path, header=None)
print(f"Features Shape: {df_feat.shape}")
tx_ids_feat = df_feat[0]
timesteps = df_feat[1]
print(f"Unique txIds in features: {tx_ids_feat.nunique()}")
print(f"Timestep range: {timesteps.min()} to {timesteps.max()} (Unique timesteps: {timesteps.nunique()})")
print(f"Nodes per timestep: min={timesteps.value_counts().min()}, max={timesteps.value_counts().max()}, mean={timesteps.value_counts().mean():.1f}")
print(f"Features NaN count: {df_feat.isna().sum().sum()}")
print(f"Number of feature columns (excluding txId and timestep): {df_feat.shape[1] - 2}")

print("\n=== 4. EDGELIST FILE AUDIT ===")
df_edges = pd.read_csv(edge_path)
print(f"Edgelist Shape: {df_edges.shape}")
print(f"Columns: {list(df_edges.columns)}")
src_col = df_edges.columns[0]
dst_col = df_edges.columns[1]
print(f"Unique src: {df_edges[src_col].nunique()}, Unique dst: {df_edges[dst_col].nunique()}")
print(f"Duplicate edges: {df_edges.duplicated().sum()}")

# Check alignment
feat_set = set(df_feat[0].astype(int))
class_set = set(df_classes['txId'].astype(int))
edge_nodes_set = set(df_edges[src_col].astype(int)).union(set(df_edges[dst_col].astype(int)))

print("\n=== 5. ALIGNMENT & INTEGRITY ===")
print(f"txIds in Features but not Classes: {len(feat_set - class_set)}")
print(f"txIds in Classes but not Features: {len(class_set - feat_set)}")
print(f"txIds in Edgelist not in Features: {len(edge_nodes_set - feat_set)}")

# Check timestep distribution of classes
df_merged = df_feat[[0, 1]].rename(columns={0: 'txId', 1: 'timestep'}).merge(df_classes, on='txId')
print("\n=== 6. CLASS DISTRIBUTION BY TIMESTEP RANGE ===")
print("Train (ts 1-30):")
print(df_merged[df_merged['timestep'] <= 30]['class'].value_counts())
print("Validation (ts 31-34):")
print(df_merged[(df_merged['timestep'] >= 31) & (df_merged['timestep'] <= 34)]['class'].value_counts())
print("Test (ts 35-49):")
print(df_merged[df_merged['timestep'] >= 35]['class'].value_counts())
