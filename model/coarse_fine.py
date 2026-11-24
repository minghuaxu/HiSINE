"""Coarse bin proposals and local endpoint refinement for HiSINE inference."""
import torch
from torch import nn
from torch.nn import functional as F

NB = 16


def bin_bounds(length, bins=NB):
    if length < 0 or bins < 1:
        raise ValueError('invalid length/bins')
    return [(length * b // bins, length * (b + 1) // bins) for b in range(bins)]


def proposal_specs(start, end, valid_bins, lengths, top_k, margin):
    """Select top-k coarse bins per endpoint and expand to local ROI windows."""
    lens = lengths.detach().cpu().tolist()
    masks = valid_bins.detach().cpu()
    specs = []
    for kind, logits in enumerate((start, end)):
        scores = logits.detach().float().cpu()
        for owner, length in enumerate(lens):
            available = [b for b in range(scores.shape[1]) if masks[owner, b]]
            chosen = sorted(available, key=lambda b: (-float(scores[owner, b]), b))[:top_k]
            bounds = bin_bounds(length, scores.shape[1])
            for b in chosen:
                lo = bounds[max(0, b - margin)][0]
                hi = bounds[min(len(bounds) - 1, b + margin)][1]
                specs.append((owner, kind, b, lo, hi, False))
    return specs


class EndpointRefiner(nn.Module):
    """Shared local convolution with coarse context and a no-endpoint class."""
    def __init__(self, hidden):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(hidden * 2 + 2, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.conv1 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.conv2 = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.norm = nn.LayerNorm(hidden)
        self.position_head = nn.Linear(hidden, 1)
        self.null_head = nn.Linear(hidden, 1)

    def forward(self, base, bins, specs):
        if not specs:
            raise ValueError('refiner requires at least one nonempty region')
        device = base.device
        owner = torch.tensor([r[0] for r in specs], device=device)
        kind = torch.tensor([r[1] for r in specs], device=device)
        centre = torch.tensor([r[2] for r in specs], device=device)
        left = torch.tensor([r[3] for r in specs], device=device)
        widths = torch.tensor([r[4] - r[3] for r in specs], device=device)
        local = torch.arange(int(widths.max()), device=device)[None]
        valid = local < widths[:, None]
        index = (left[:, None] + local).clamp(max=base.shape[1] - 1)
        cropped = base[owner[:, None], index]
        context = bins[owner, centre][:, None].expand(-1, index.shape[1], -1)
        relative = 2. * local.float() / (widths[:, None] - 1).clamp_min(1) - 1.
        kind_feature = kind[:, None].expand_as(index).float()
        values = torch.cat((cropped, context.to(cropped.dtype),
                            relative[..., None].to(cropped.dtype), kind_feature[..., None].to(cropped.dtype)), -1)
        x = self.input(values).masked_fill(~valid[..., None], 0.)
        y = F.gelu(self.conv1(x.transpose(1, 2))).masked_fill(~valid[:, None], 0.)
        y = self.conv2(y).transpose(1, 2)
        x = self.norm(x + y).masked_fill(~valid[..., None], 0.)
        position = self.position_head(x).squeeze(-1).masked_fill(~valid, -torch.inf)
        pooled = x.masked_fill(~valid[..., None], -torch.inf).amax(1)
        return dict(roi_logits=position, roi_null_logits=self.null_head(pooled).squeeze(-1),
                    roi_valid=valid, roi_specs=specs)


def endpoint_maps(refined, coarse_start, coarse_end, batch_size, length):
    """Fuse predicted ROI endpoint scores with coarse bin probabilities."""
    logits, null, valid = (refined[k] for k in ('roi_logits', 'roi_null_logits', 'roi_valid'))
    specs = refined['roi_specs']
    maps, masks = [], []
    for kind, coarse in enumerate((coarse_start, coarse_end)):
        chosen = [i for i, r in enumerate(specs) if r[1] == kind and not r[5]]
        selected = [specs[i] for i in chosen]
        local = logits[chosen].float().masked_fill(~valid[chosen], -torch.inf)
        peak = local.amax(1, keepdim=True)
        scores = (local - peak).exp() * torch.sigmoid(peak - null[chosen, None].float())
        owners = torch.tensor([r[0] for r in selected], device=logits.device)
        centres = torch.tensor([r[2] for r in selected], device=logits.device)
        coarse_score = coarse[owners, centres].float().sigmoid()
        scores = torch.sqrt((scores * coarse_score[:, None]).clamp_min(1e-12))
        scores = scores.masked_fill(~valid[chosen], 0.)
        left = torch.tensor([r[3] for r in selected], device=logits.device)
        index = (left[:, None] + torch.arange(logits.shape[1], device=logits.device)[None]).clamp(max=length - 1)
        index = owners[:, None] * length + index
        flat = torch.zeros(batch_size * length, device=logits.device)
        flat = flat.scatter_reduce(0, index.flatten(), scores.flatten(), reduce='amax', include_self=True)
        covered = torch.zeros(batch_size * length, device=logits.device)
        covered.scatter_add_(0, index.flatten(), valid[chosen].float().flatten())
        mask = covered.reshape(batch_size, length).gt(0)
        maps.append(torch.logit(flat.reshape(batch_size, length).clamp(1e-6, 1 - 1e-6)).masked_fill(~mask, -torch.inf))
        masks.append(mask)
    return maps[0], maps[1], masks[0], masks[1]
