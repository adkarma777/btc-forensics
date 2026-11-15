import sys, traceback, json, pathlib, os
print('START')
sys.path.append('src')
print('PATH ADDED')
try:
    from data_loader import load_elliptic_dataset
    from temporal_split import create_temporal_splits, filter_temporal_edges
    print('IMPORT SUCCESS')
    features, node_ids, timestamps, labels, edge_index = load_elliptic_dataset()
    print('num_nodes', features.shape[0])
    print('feature_dim', features.shape[1])
    train_mask, val_mask, test_mask = create_temporal_splits(timestamps)
    print('train', int(train_mask.sum()), 'val', int(val_mask.sum()), 'test', int(test_mask.sum()))
    filtered_edge_index = filter_temporal_edges(edge_index, timestamps)
    print('original_edges', edge_index.shape[1], 'filtered_edges', filtered_edge_index.shape[1])
except Exception as e:
    print('ERROR')
    traceback.print_exc()

