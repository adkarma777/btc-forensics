import torch, numpy as np
from torch.serialization import add_safe_globals
ckpt_path = r'C:\Users\advis\Documents\btc-forensics\dev_investigation\training_runs\run_20261103_121836\E1_best.ckpt'
with add_safe_globals([np.core.multiarray._reconstruct]):
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
print('Keys:', list(ckpt.keys()))
if 'config' in ckpt:
    print('Config:', ckpt['config'])
if 'scaler_local' in ckpt:
    print('Scaler local mean shape', ckpt['scaler_local']['mean'].shape)
if 'dataset_hash' in ckpt:
    print('Dataset hash', ckpt['dataset_hash'])

