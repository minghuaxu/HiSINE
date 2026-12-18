"""HiSINE inference model: NT-v2 backbone -> coarse-to-fine span prediction & Integrity gate."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from coarse_fine import EndpointRefiner, endpoint_maps, proposal_specs

CHECKPOINT_SCHEMA = 'hisine_v66_coarse_fine_checkpoint_v1'
INPUTS = ('input_ids', 'attention_mask', 'offsets', 'lengths', 'base_ids')


@torch.no_grad()
def pair_spans(start_probs, end_probs, length, *, inside_probs=None,
               min_len=1, max_spans=1, tau_span=.25, top_k=16, floor=.05):
    """Pair start/end candidates using interior geometric mean and keep top scoring span(s)."""
    length = int(length)
    if length < 1 or min_len < 1 or top_k < 1 or max_spans < 1:
        raise ValueError('invalid pairing dimensions')
    if len(start_probs) < length or len(end_probs) < length:
        raise ValueError('boundary probabilities shorter than sequence')
    if inside_probs is not None and len(inside_probs) < length:
        raise ValueError('inside probabilities shorter than sequence')
    starts = sorted((i for i in range(length) if start_probs[i] >= floor),
                    key=lambda i: (-start_probs[i], i))[:top_k]
    ends = sorted((j for j in range(1, length + 1) if end_probs[j - 1] >= floor),
                  key=lambda j: (-end_probs[j - 1], j))[:top_k]
    log_prefix = [0.]
    if inside_probs is not None:
        for p in inside_probs[:length]:
            log_prefix.append(log_prefix[-1] + math.log(max(1e-6, min(1., float(p)))))
    candidates = []
    for i in starts:
        for j in ends:
            if j - i < min_len:
                continue
            interior = (math.exp((log_prefix[j] - log_prefix[i]) / (j - i))
                        if inside_probs is not None else 1.)
            score = float(start_probs[i]) * float(end_probs[j - 1]) * interior
            candidates.append((score, i, j))
    candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
    chosen = []
    for score, i, j in candidates:
        if score < tau_span:
            break
        if any(not (j <= a or i >= b) for a, b in chosen):
            continue
        chosen.append((i, j))
        if len(chosen) >= max_spans:
            break
    return sorted(chosen)


class CoarseFineGateSpanModel(nn.Module):
    def __init__(self, backbone, hidden=256, bins=16, dropout=.2, train_layers=6,
                 coarse_top_k=4, roi_margin_bins=1, arch='coarse_fine'):
        super().__init__()
        self.backbone = backbone
        self.hidden = hidden
        self.bins = bins
        self.train_layers = train_layers
        if arch not in ('coarse_fine', 'single_dense'):
            raise ValueError('arch must be coarse_fine or single_dense')
        self.arch = arch
        if not 1 <= coarse_top_k <= bins or not 1 <= roi_margin_bins < bins:
            raise ValueError('invalid coarse proposal count or ROI margin')
        self.coarse_top_k = coarse_top_k
        self.roi_margin_bins = roi_margin_bins
        layers = backbone.encoder.layer
        if not 1 <= train_layers < len(layers) or hidden % 2 or bins < 1:
            raise ValueError('invalid train_layers/hidden/bins')
        self.adapter = nn.Sequential(
            nn.Linear(backbone.config.hidden_size, hidden),
            nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
        )
        self.base_embedding = nn.Embedding(7, hidden, padding_idx=6)
        self.offset_embedding = nn.Embedding(7, hidden)
        self.base_refine = nn.Sequential(
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
        )
        self.base_norm = nn.LayerNorm(hidden)
        self.bin_encoder = nn.Sequential(
            nn.Conv1d(hidden + 1, hidden, 3, padding=1), nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 3, padding=1), nn.GELU(),
        )
        self.presence = nn.Sequential(
            nn.Linear(hidden + 2, hidden), nn.LayerNorm(hidden),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )
        if arch == 'single_dense':
            self.dense_start_head = nn.Linear(hidden, 1)
            self.dense_end_head = nn.Linear(hidden, 1)
        else:
            self.coarse_start_head = nn.Linear(hidden, 1)
            self.coarse_end_head = nn.Linear(hidden, 1)
            self.refiner = EndpointRefiner(hidden)
        self.inside_head = nn.Linear(hidden, 1)

    def base_features(self, input_ids, attention_mask, offsets, lengths, base_ids):
        if (lengths < 1).any():
            raise ValueError('empty input window')
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                            output_hidden_states=True)
        token = self.adapter(out.hidden_states[-1])
        content = attention_mask.bool() & offsets[..., 1].gt(offsets[..., 0])
        if not content.any(-1).all():
            raise ValueError('no content tokens')
        coords = torch.arange(base_ids.shape[1], device=token.device)[None].expand(len(input_ids), -1)
        base_pos = torch.minimum(coords, lengths[:, None] - 1)
        token_idx = torch.searchsorted(offsets[..., 1].cummax(-1).values.contiguous(),
                                       base_pos.contiguous(), right=True)
        selected = token.gather(1, token_idx[..., None].expand(-1, -1, token.shape[-1]))
        starts = offsets[..., 0].gather(1, token_idx)
        within = (torch.minimum(coords, lengths[:, None]) - starts).clamp(0, 6)
        bp = selected + self.offset_embedding(within) + self.base_embedding(base_ids)
        valid = coords < lengths[:, None]
        bp = bp.masked_fill(~valid[..., None], 0)
        refined = self.base_refine[1](self.base_refine[0](bp.transpose(1, 2)))
        refined = refined.masked_fill(~valid[:, None], 0)
        bp = self.base_norm(bp + self.base_refine[2](refined).transpose(1, 2))
        return bp.masked_fill(~valid[..., None], 0), valid

    def pooled_bins(self, bp, lengths, return_mask=False):
        b, n, h = bp.shape
        idx = torch.arange(n, device=bp.device)[None].expand(b, -1)
        bin_id = (((idx + 1) * self.bins - 1) // lengths[:, None]).clamp(max=self.bins - 1)
        valid = idx < lengths[:, None]
        total = torch.zeros(b, self.bins, h, device=bp.device, dtype=torch.float32)
        count = torch.zeros(b, self.bins, device=bp.device, dtype=torch.float32)
        total.scatter_add_(1, bin_id[..., None].expand(-1, -1, h), bp.float() * valid[..., None])
        count.scatter_add_(1, bin_id, valid.float())
        pooled = (total / count.clamp_min(1)[..., None]).to(bp.dtype)
        return (pooled, count.gt(0)) if return_mask else pooled

    def forward(self, input_ids, attention_mask, offsets, lengths, base_ids):
        bp, valid = self.base_features(input_ids, attention_mask, offsets, lengths, base_ids)
        pooled, bin_valid = self.pooled_bins(bp, lengths, return_mask=True)
        local = pooled.masked_fill(~bin_valid[..., None], 0)
        # Keep the reserved checkpoint inputs at zero (one per bin, two for the gate).
        local = F.pad(local, (0, 1))
        encoded = self.bin_encoder(local.transpose(1, 2))
        bin_features = encoded.transpose(1, 2).masked_fill(~bin_valid[..., None], 0.)
        if self.arch == 'single_dense':
            coarse_start = coarse_end = bin_features.new_full(
                (len(lengths), self.bins), -torch.inf)
        else:
            coarse_start = self.coarse_start_head(bin_features).squeeze(-1).masked_fill(~bin_valid, -torch.inf)
            coarse_end = self.coarse_end_head(bin_features).squeeze(-1).masked_fill(~bin_valid, -torch.inf)
        gate_encoded = encoded.masked_fill(~bin_valid[:, None], -torch.inf).amax(-1)
        presence = self.presence(F.pad(gate_encoded, (0, 2))).squeeze(-1)
        base = bp[:, :-1]
        inside = self.inside_head(base).squeeze(-1).masked_fill(~valid[:, :-1], -torch.inf)
        if self.arch == 'single_dense':
            start = self.dense_start_head(base).squeeze(-1).masked_fill(~valid[:, :-1], -torch.inf)
            end = self.dense_end_head(base).squeeze(-1).masked_fill(~valid[:, :-1], -torch.inf)
            return dict(presence_logit=presence, inside_logits=inside,
                        start_logits=start, end_logits=end, bin_valid=bin_valid,
                        base_features=base, bin_features=bin_features, lengths=lengths,
                        roi_specs=[])
        specs = proposal_specs(coarse_start, coarse_end, bin_valid, lengths,
                               self.coarse_top_k, self.roi_margin_bins)
        refined = self.refiner(base, bin_features, specs)
        start, end, start_mask, end_mask = endpoint_maps(refined, coarse_start, coarse_end,
                                                         len(lengths), base.shape[1])
        return dict(presence_logit=presence, inside_logits=inside,
                    start_logits=start, end_logits=end, coarse_start_logits=coarse_start,
                    coarse_end_logits=coarse_end, bin_valid=bin_valid,
                    base_features=base, bin_features=bin_features, lengths=lengths,
                    proposal_start_mask=start_mask, proposal_end_mask=end_mask, **refined)

    def decode(self, output, lengths, tau_gate=.5, max_spans=1, **pair_kwargs):
        results = []
        presence = output['presence_logit'].float().sigmoid().cpu()
        starts = output['start_logits'].float().sigmoid().cpu()
        ends = output['end_logits'].float().sigmoid().cpu()
        inside = output['inside_logits'].float().sigmoid().cpu()
        for i, length in enumerate(lengths):
            if float(presence[i]) < tau_gate:
                results.append([])
            else:
                results.append(pair_spans(starts[i].tolist(), ends[i].tolist(), int(length),
                                          inside_probs=inside[i].tolist(),
                                          max_spans=max_spans, **pair_kwargs))
        return results
