import torch, os
from torch.serialization import add_safe_globals
import numpy as np
add_safe_globals([np.core.multiarray._reconstruct])
ckpt_dir = r'C:\Users\advis\Documents\btc-forensics\dev_investigation\training_runs\run_20261103_121836'
for name in ['E1','E2','E3','E4','E5','E6']:
    path = os.path.join(ckpt_dir, f'{name}_best.ckpt')
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    print('---', name, '---')
    print('seed', ckpt.get('seed'))
    print('features', ckpt['config'].get('features'))
    print('adjacency', ckpt['config'].get('adjacency'))
    print('best_threshold', ckpt.get('best_threshold'))
    print('test_metrics', ckpt.get('test_metrics'))

