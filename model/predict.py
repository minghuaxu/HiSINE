"""Predict Integrity scores and boundary spans for FASTA candidate windows."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from common import amp_context, digest
from data import Collate, GateSpanDataset, normalize_sequence, to_device
from inference import load_model
from model import INPUTS


def read_fasta(path):
    name, parts = None, []
    seen = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if name is not None:
                    yield name, normalize_sequence(''.join(parts))
                name = line[1:].split()[0]
                if name in seen:
                    raise ValueError('duplicate FASTA UID: ' + name)
                seen.add(name)
                parts = []
            elif name is None:
                raise ValueError('FASTA sequence before header')
            else:
                parts.append(line)
    if name is not None:
        yield name, normalize_sequence(''.join(parts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checkpoint', 'backbone', 'fasta', 'output'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--tau-gate', type=float, default=0.5,
                   help='Integrity gate threshold (default: 0.5; use 0.75 for all-species HiSINE*)')
    a = p.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, tokenizer, c = load_model(a.checkpoint, a.backbone, device)
    rows = [dict(uid=uid, window=seq) for uid, seq in read_fasta(a.fasta)]
    loader = DataLoader(
        GateSpanDataset(rows, tokenizer, max_tokens=c['run_config']['args']['max_tokens']),
        batch_size=a.batch_size,
        collate_fn=Collate(tokenizer.pad_token_id),
    )
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    temporary = out.with_suffix(out.suffix + '.tmp')
    with torch.no_grad(), temporary.open('x') as f:
        for batch in loader:
            batch = to_device(batch, device)
            with amp_context(device):
                output = model(**{k: batch[k] for k in INPUTS})
            complete = output['presence_logit'].float().sigmoid().cpu()
            spans = model.decode(output, batch['lengths'].cpu(), tau_gate=a.tau_gate, max_spans=1)
            for i, uid in enumerate(batch['uids']):
                f.write(json.dumps(dict(
                    uid=uid,
                    complete_prob=float(complete[i]),
                    pred_spans=[[s, e] for s, e in spans[i]],
                    checkpoint_update=c['update'],
                )) + '\n')
    temporary.replace(out)
    print(json.dumps(dict(windows=len(rows), output=str(out), checkpoint_sha256=digest(a.checkpoint))))


if __name__ == '__main__':
    main()
