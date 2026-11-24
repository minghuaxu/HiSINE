"""Checkpoint loader for HiSINE inference."""
import torch
from transformers import AutoTokenizer

from model import CHECKPOINT_SCHEMA, CoarseFineGateSpanModel
from safe_nt_backbone_loader import load_verified_nt_backbone


def _adapt_state_dict(state, hidden):
    """Strip training-only identity head and unused zero-padded composition slots."""
    adapted = {}
    for k, v in state.items():
        if k.startswith('identity_head.'):
            continue
        if k == 'bin_encoder.0.weight' and v.ndim == 3 and v.shape[1] == hidden + 1:
            v = v[:, :hidden, :].contiguous()
        elif k == 'presence.0.weight' and v.ndim == 2 and v.shape[1] == hidden + 2:
            v = v[:, :hidden].contiguous()
        adapted[k] = v
    return adapted


def load_model(checkpoint, backbone_path, device):
    c = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if c.get('schema') != CHECKPOINT_SCHEMA or c['run_config']['args'].get('synthetic_backbone'):
        raise ValueError('inference requires a valid HiSINE checkpoint')
    config = c['run_config']
    args = config['args']
    tokenizer = AutoTokenizer.from_pretrained(backbone_path, trust_remote_code=True, local_files_only=True)
    backbone, report = load_verified_nt_backbone(backbone_path)
    if report['checkpoint_sha256'] != c['backbone_sha256']:
        raise ValueError('raw backbone differs from checkpoint')
    hidden = args['hidden']
    model = CoarseFineGateSpanModel(
        backbone,
        hidden=hidden,
        dropout=args['dropout'],
        train_layers=args['train_layers'],
        coarse_top_k=args['coarse_top_k'],
        roi_margin_bins=args['roi_margin_bins'],
        arch=args.get('arch', 'coarse_fine'),
    )
    model.load_state_dict(_adapt_state_dict(c['model'], hidden), strict=True)
    metadata = {'update': c['update'], 'run_config': config, 'schema': c['schema']}
    del c
    model.to(device).eval()
    return model, tokenizer, metadata
