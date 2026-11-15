import sys, traceback, json
sys.path.append('src')
from data_loader import load_elliptic_dataset
from temporal_split import create_temporal_splits
import numpy as np

try:
    dataset = load_elliptic_dataset()
features = dataset.features
node_ids = dataset.node_ids
timestamps = dataset.timesteps
labels = dataset.labels
edge_index = dataset.edge_index
features = dataset.features
node_ids = dataset.node_ids
timestamps = dataset.timesteps
labels = dataset.labels
edge_index = dataset.edge_index
    num_nodes = features.shape[0]
    feature_dim = features.shape[1]
    print('NUM_NODES', num_nodes)
    print('FEATURE_DIM', feature_dim)
    # temporal splits
    splits = create_temporal_splits(timestamps, labels, features)
    print('TRAIN_NODES', int(splits.train_mask.sum()))
    print('VAL_NODES', int(splits.val_mask.sum()))
    print('TEST_NODES', int(splits.test_mask.sum()))
    # edge filtering: keep edges where src timestep <= dst timestep
    src_ts = timestamps[edge_index[0]]
    dst_ts = timestamps[edge_index[1]]
    mask = src_ts <= dst_ts
    filtered_edges = edge_index[:, mask]
    print('ORIGINAL_EDGES', edge_index.shape[1])
    print('FILTERED_EDGES', filtered_edges.shape[1])
except Exception as e:
    print('ERROR')
    traceback.print_exc()
