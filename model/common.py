"""Common utilities for HiSINE inference."""
import hashlib
from contextlib import nullcontext


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def amp_context(device):
    """Use CUDA fp16 only; avoid CPU fp16 autocast errors."""
    if device.type == 'cuda':
        import torch
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    return nullcontext()
