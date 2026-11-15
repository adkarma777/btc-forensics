import os, pandas as pd, numpy as np, json, sys
# locate dataset directory (try both possible locations)
base_dirs = ['data/elliptic_bitcoin_dataset','data/elliptic']
DATA_DIR = None
for d in base_dirs:
    if os.path.isdir(d):
        DATA_DIR = d
        break
if DATA_DIR is None:
    print('Dataset directory not found')
    sys.exit(1)
features_path = os.path.join(DATA_DIR, 'elliptic_txs_features.csv')
edgelist_path = os.path.join(DATA_DIR, 'elliptic_txs_edgelist.csv')
# Load features (no header)
feat = pd.read_csv(features_path, header=None)
# Columns: 0=txId, 1=timestep, others are features
tx_ids = feat[0].astype(np.int64).values
timesteps = feat[1].astype(np.int32).values
id_to_ts = dict(zip(tx_ids, timesteps))
# Load edges (CSV with header)
edges = pd.read_csv(edgelist_path)
src = edges.iloc[:,0].astype(np.int64).values
dst = edges.iloc[:,1].astype(np.int64).values
num_edges = len(src)
# Compute statistics
same_ts = sum(1 for s,d in zip(src,dst) if id_to_ts.get(s) == id_to_ts.get(d))
source_gt_dst = sum(1 for s,d in zip(src,dst) if id_to_ts.get(s) > id_to_ts.get(d))
# Nodes with at least one outgoing neighbor that is later in time
nodes_with_later_outgoing = set()
for s,d in zip(src,dst):
    if id_to_ts.get(s) < id_to_ts.get(d):
        nodes_with_later_outgoing.add(s)
# Nodes that could receive future information under outgoing adjacency (i.e., have incoming edge from later node)
nodes_receiving_future = set()
for s,d in zip(src,dst):
    if id_to_ts.get(s) > id_to_ts.get(d):
        nodes_receiving_future.add(d)
result = {
    'num_edges': int(num_edges),
    'same_timestep_edges': int(same_ts),
    'source_gt_dst_edges': int(source_gt_dst),
    'nodes_with_later_outgoing': len(nodes_with_later_outgoing),
    'nodes_receiving_future_info': len(nodes_receiving_future)
}
print(json.dumps(result, indent=2))

