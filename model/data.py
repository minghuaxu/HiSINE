"""Inference dataset and collation for HiSINE."""
import torch
from torch.utils.data import Dataset

IUPAC_AMBIGUOUS = frozenset('RYSWKMBDHV')


def normalize_sequence(sequence):
    """Map length-preserving IUPAC ambiguity codes to N; reject other symbols."""
    seq = sequence.upper()
    unsupported = set(seq) - set('ACGTN') - IUPAC_AMBIGUOUS
    if unsupported:
        raise ValueError(f'unsupported sequence symbols: {sorted(unsupported)}')
    return ''.join(base if base in 'ACGTN' else 'N' for base in seq)


class GateSpanDataset(Dataset):
    def __init__(self, samples, tokenizer, max_tokens=2050):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens
        self.special_ids = set(tokenizer.all_special_ids)

    def __len__(self):
        return len(self.samples)

    def _tokenize(self, uid, window):
        seq = normalize_sequence(window)
        ids = self.tokenizer(seq, truncation=False, add_special_tokens=True)['input_ids']
        if len(ids) > self.max_tokens:
            raise ValueError(f'{uid}: {len(ids)} tokens > {self.max_tokens}')
        offsets, pos = [], 0
        for token_id, token in zip(ids, self.tokenizer.convert_ids_to_tokens(ids)):
            if token_id in self.special_ids:
                offsets.append((0, 0))
            else:
                if seq[pos:pos + len(token)] != token or not 1 <= len(token) <= 6:
                    raise ValueError(f'{uid}: token cannot be mapped exactly: {token}')
                offsets.append((pos, pos + len(token)))
                pos += len(token)
        if pos != len(seq):
            raise ValueError(f'{uid}: tokenizer did not consume full sequence')
        return seq, ids, offsets

    def __getitem__(self, index):
        s = self.samples[index]
        seq, ids, offsets = self._tokenize(s['uid'], s['window'])
        return dict(
            input_ids=torch.tensor(ids),
            offsets=torch.tensor(offsets),
            base_ids=torch.tensor(['ACGTN'.index(c) for c in seq] + [5]),
            length=len(seq),
            uid=s['uid'],
        )


class Collate:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        b, t = len(rows), max(len(x['input_ids']) for x in rows)
        n = max(x['length'] for x in rows) + 1
        ids = torch.full((b, t), self.pad_id, dtype=torch.long)
        mask = torch.zeros((b, t), dtype=torch.bool)
        offsets = torch.zeros((b, t, 2), dtype=torch.long)
        base_ids = torch.full((b, n), 6, dtype=torch.long)
        for i, row in enumerate(rows):
            k = len(row['input_ids'])
            ids[i, :k] = row['input_ids']
            mask[i, :k] = True
            offsets[i, :k] = row['offsets']
            base_ids[i, :row['length'] + 1] = row['base_ids']
        return dict(
            input_ids=ids,
            attention_mask=mask,
            offsets=offsets,
            base_ids=base_ids,
            lengths=torch.tensor([x['length'] for x in rows]),
            uids=[x['uid'] for x in rows],
        )


def to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
