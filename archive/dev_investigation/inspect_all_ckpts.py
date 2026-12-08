import torch
import numpy as np
from torch.serialization import add_safe_globals
import os
import json

ckpt_dir = r'C:\Users\advis\Documents\btc-forensics\dev_investigation\training_runs\run_20261103_121836'
ckpt_paths = [os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith('.ckpt')]

# Register safe globals for loading legacy checkpoints
import torch.serialization as _ts
_ts.add_safe_globals([np.core.multiarray._reconstruct])
# Load checkpoints
for path in ckpt_paths:
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    print('===', os.path.basename(path), '===')
    keys = list(ckpt.keys())
    print('Keys:', keys)
    if 'config' in ckpt:
        print('Config:', ckpt['config'])
    if 'scaler_local' in ckpt:
        print('Scaler local mean shape:', ckpt['scaler_local']['mean'].shape)
    if 'scaler_full' in ckpt:
        print('Scaler full mean shape:', ckpt['scaler_full']['mean'].shape)
    if 'dataset_hash' in ckpt:
        print('Dataset hash:', ckpt['dataset_hash'])
    if 'threshold' in ckpt:
        print('Threshold used for test:', ckpt['threshold'])
    if 'test_ids' in ckpt:
        print('Number of test IDs stored:', len(ckpt['test_ids']))
    print('---')
    for path in ckpt_paths:
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        print('===', os.path.basename(path), '===')
        keys = list(ckpt.keys())
        print('Keys:', keys)
        if 'config' in ckpt:
            print('Config:', ckpt['config'])
        if 'scaler_local' in ckpt:
            print('Scaler local mean shape:', ckpt['scaler_local']['mean'].shape)
        if 'scaler_full' in ckpt:
            print('Scaler full mean shape:', ckpt['scaler_full']['mean'].shape)
        if 'dataset_hash' in ckpt:
            print('Dataset hash:', ckpt['dataset_hash'])
        if 'threshold' in ckpt:
            print('Threshold used for test:', ckpt['threshold'])
        if 'test_ids' in ckpt:
            print('Number of test IDs stored:', len(ckpt['test_ids']))
        print('---')
