import os, json, torch, numpy as np
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))  # add project root to path
from src.models import SparseGCN, DirectedSparseGCN, HybridGCN, DirectedHybridGCN
from src.graph_builder import build_sparse_normalized_laplacian, build_directed_sparse_laplacians
from src.data_loader import load_elliptic_dataset

def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=False)

def instantiate_model(config):
    model_name = config['model']
    features = config['features']
    adj_type = config['adjacency']
    in_dim = 93 if features == 'local' else 165
    if model_name in ['E1', 'E2', 'E6']:
        # Local feature models
        if adj_type is None:
            return SparseGCN(in_dim=in_dim)
        else:
            return DirectedSparseGCN(in_dim=in_dim)
    else:
        # Hybrid models (full features)
        if adj_type is None:
            return HybridGCN(in_dim=in_dim)
        else:
            return DirectedHybridGCN(in_dim=in_dim)

def validate_checkpoint(ckpt_path, dataset):
    result = {'checkpoint': os.path.basename(ckpt_path)}
    try:
        ckpt = load_checkpoint(ckpt_path)
        result['load_success'] = True
    except Exception as e:
        result['load_success'] = False
        result['error'] = f'Load error: {e}'
        return result
    config = ckpt.get('config', {})
    result['config'] = config
    # Instantiate model
    try:
        model = instantiate_model(config)
        result['architecture'] = model.__class__.__name__
    except Exception as e:
        result['architecture_error'] = str(e)
        return result
    # Verify feature dimension
    expected_dim = 93 if config.get('features') == 'local' else 165
    actual_dim = dataset.feature_dim
    result['feature_dim_match'] = (expected_dim == actual_dim)
    # Verify adjacency type
    adj_type = config.get('adjacency')
    result['adjacency_type'] = adj_type if adj_type else 'symmetric'
    # Build adjacency matrices
    try:
        if adj_type in (None, 'symm_adj'):
            adj = build_sparse_normalized_laplacian(dataset.edge_index, dataset.num_nodes)
            adj_in = adj_out = None
        else:
            adj_in, adj_out = build_directed_sparse_laplacians(dataset.edge_index, dataset.num_nodes)
            adj = None
        result['adjacency_built'] = True
    except Exception as e:
        result['adjacency_error'] = str(e)
        result['adjacency_built'] = False
        return result
    # Scaler validation
    scaler = ckpt.get('scaler')
    if scaler is None:
        result['scaler_present'] = False
    else:
        result['scaler_present'] = True
        mean = scaler.get('mean')
        std = scaler.get('std')
        # simple check: apply transformation and ensure finite
        try:
            feats = dataset.features.astype(np.float32)
            transformed = (feats - mean) / std
            result['scaler_finite'] = np.isfinite(transformed).all()
        except Exception as e:
            result['scaler_finite'] = False
            result['scaler_error'] = str(e)
    # Prepare tensor input
    x_tensor = torch.from_numpy(dataset.features.astype(np.float32))
    # Load state dict
    try:
        model.load_state_dict(ckpt['state_dict'], strict=True)
        result['state_dict_strict'] = True
    except Exception as e:
        result['state_dict_strict'] = False
        result['state_dict_error'] = str(e)
        return result
    # Inference
    model.eval()
    with torch.no_grad():
        try:
            if isinstance(model, (SparseGCN, HybridGCN)):
                logits = model(x_tensor, adj)
            else:
                logits = model(x_tensor, adj_in, adj_out)
            result['logits_shape'] = list(logits.shape)
            result['logits_finite'] = torch.isfinite(logits).all().item()
            probs = torch.softmax(logits, dim=-1)
            result['probs_shape'] = list(probs.shape)
            result['probs_finite'] = torch.isfinite(probs).all().item()
        except Exception as e:
            result['inference_error'] = str(e)
            result['logits_finite'] = False
    # Threshold validity
    thresh = ckpt.get('best_threshold')
    if isinstance(thresh, (float, int)):
        result['threshold_valid'] = 0.0 <= thresh <= 1.0
    else:
        result['threshold_valid'] = False
    # Test metrics comparison
    ckpt_metrics = ckpt.get('test_metrics')
    result['ckpt_metrics_present'] = ckpt_metrics is not None
    # Load report metrics for this model (if available)
    report_path = os.path.abspath('PHASE2L_TRAINING_AND_EVALUATION_REPORT.md')
    if os.path.exists(report_path):
        try:
            with open(report_path, 'r') as f:
                report_text = f.read()
            # naive extraction: look for line containing model name
            import re
            pattern = rf"{config.get('model')}[^\n]*precision[^\n]*"
            match = re.search(pattern, report_text, re.IGNORECASE)
            result['report_match'] = bool(match)
        except Exception as e:
            result['report_error'] = str(e)
    else:
        result['report_present'] = False
    # Final pass/fail determination
    checks = [
        result.get('load_success'),
        result.get('architecture'),
        result.get('feature_dim_match'),
        result.get('adjacency_built'),
        result.get('scaler_present'),
        result.get('scaler_finite'),
        result.get('state_dict_strict'),
        result.get('logits_finite'),
        result.get('probs_finite'),
        result.get('threshold_valid'),
        result.get('ckpt_metrics_present'),
    ]
    result['final_status'] = 'PASS' if all(c for c in checks if c is not None) else 'FAIL'
    return result

def main():
    # Load dataset once
    ds = load_elliptic_dataset()
    ckpt_dir = r'C:\Users\advis\Documents\btc-forensics\dev_investigation\training_runs\run_20261103_121836'
    ckpt_files = [os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith('.ckpt')]
    all_results = []
    for ckpt_path in sorted(ckpt_files):
        res = validate_checkpoint(ckpt_path, ds)
        all_results.append(res)
    # Write report
    report_path = os.path.abspath('dev_investigation/CHECKPOINT_VALIDATION_REPORT.md')
    with open(report_path, 'w') as f:
        f.write('# CHECKPOINT VALIDATION REPORT\n\n')
        f.write('| Checkpoint | Load | Architecture | Feature Dim Match | Adjacency | Scaler Present | Scaler Finite | State Dict Strict | Logits Finite | Probs Finite | Threshold Valid | Final Status |\n')
        f.write('|---|---|---|---|---|---|---|---|---|---|---|---|\n')
        for r in all_results:
            f.write(f"| {r['checkpoint']} | {r.get('load_success')} | {r.get('architecture')} | {r.get('feature_dim_match')} | {r.get('adjacency_type')} | {r.get('scaler_present')} | {r.get('scaler_finite')} | {r.get('state_dict_strict')} | {r.get('logits_finite')} | {r.get('probs_finite')} | {r.get('threshold_valid')} | {r.get('final_status')} |\n")
    print('Report written to', report_path)

if __name__ == '__main__':
    main()
