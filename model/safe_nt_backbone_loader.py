"""Safe NT backbone loading with fail-closed audits and verification."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import torch
import transformers
from safetensors import safe_open
from transformers import AutoModelForMaskedLM


ROTARY_SUFFIX = "attention.self.rotary_embeddings.inv_freq"
BACKBONE_PREFIX = "esm."


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _nonfinite_names(module: torch.nn.Module) -> list[str]:
    bad = []
    for name, tensor in list(module.named_parameters()) + list(module.named_buffers()):
        if tensor.device.type == "meta" or not torch.isfinite(tensor.detach()).all().item():
            bad.append(name)
    return bad


def _load_backbone_safetensors(backbone: torch.nn.Module, checkpoint: Path) -> tuple[list[str], list[str], str]:
    """Load either fine-tuned backbone keys or raw NT `esm.`-prefixed keys."""
    expected = set(backbone.state_dict())
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        checkpoint_keys = set(handle.keys())
        direct_keys = expected & checkpoint_keys
        prefixed_keys = {
            name[len(BACKBONE_PREFIX):]
            for name in checkpoint_keys
            if name.startswith(BACKBONE_PREFIX)
            and name[len(BACKBONE_PREFIX):] in expected
        }
        if expected <= direct_keys:
            mapping = {name: handle.get_tensor(name) for name in expected}
            key_format = "backbone"
        elif expected <= prefixed_keys:
            mapping = {
                name[len(BACKBONE_PREFIX):]: handle.get_tensor(name)
                for name in checkpoint_keys
                if name.startswith(BACKBONE_PREFIX)
                and name[len(BACKBONE_PREFIX):] in expected
            }
            key_format = "raw_esm_prefixed"
        else:
            missing = sorted(expected - direct_keys)[:20]
            prefixed_missing = sorted(expected - prefixed_keys)[:20]
            raise RuntimeError(
                "backbone safetensors key mismatch; "
                f"missing_direct={missing}, missing_esm_prefixed={prefixed_missing}"
            )
    incompatible = backbone.load_state_dict(mapping, strict=False)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys), key_format


def load_verified_nt_backbone(
    backbone_path: str | Path,
    report_path: str | Path | None = None,
    compute_checkpoint_sha256: bool = True,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load the `.esm` module directly from safetensors and fail closed.

    Transformers 5.x may not map the checkpoint's unprefixed rotary keys to
    `.esm`.  Loading the backbone module itself from the original safetensors
    avoids silently leaving rotary buffers uninitialized.
    """
    root = Path(backbone_path).resolve()
    checkpoint = root / "model.safetensors"
    if not root.is_dir() or not checkpoint.is_file():
        raise FileNotFoundError(f"missing backbone/checkpoint: {root}")

    full_model = AutoModelForMaskedLM.from_pretrained(root, trust_remote_code=True)
    if not hasattr(full_model, "esm"):
        raise RuntimeError(f"loaded model has no .esm backbone: {type(full_model).__name__}")
    backbone = full_model.esm
    missing, unexpected, key_format = _load_backbone_safetensors(backbone, checkpoint)
    if missing or unexpected:
        raise RuntimeError(
            f"direct safetensors load mismatch; missing={missing}, unexpected={unexpected}"
        )

    checkpoint_rotary = {}
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        for name in handle.keys():
            normalized = name[len(BACKBONE_PREFIX):] if name.startswith(BACKBONE_PREFIX) else name
            if normalized.endswith(ROTARY_SUFFIX):
                checkpoint_rotary[normalized] = handle.get_tensor(name)
    loaded_buffers = dict(backbone.named_buffers())
    loaded_rotary = {
        name: tensor for name, tensor in loaded_buffers.items()
        if name.endswith(ROTARY_SUFFIX)
    }
    if len(checkpoint_rotary) != len(loaded_rotary) or set(checkpoint_rotary) != set(loaded_rotary):
        raise RuntimeError(
            "rotary key audit failed: "
            f"checkpoint={len(checkpoint_rotary)}, loaded={len(loaded_rotary)}, "
            f"missing={sorted(set(checkpoint_rotary) - set(loaded_rotary))}, "
            f"extra={sorted(set(loaded_rotary) - set(checkpoint_rotary))}"
        )
    rotary_mismatches = [
        name for name, expected in checkpoint_rotary.items()
        if not torch.equal(expected, loaded_rotary[name].detach().cpu())
    ]
    if rotary_mismatches:
        raise RuntimeError(f"rotary tensor mismatch: {rotary_mismatches}")

    meta_names = [
        name for name, tensor in list(backbone.named_parameters()) + list(backbone.named_buffers())
        if tensor.device.type == "meta"
    ]
    if meta_names:
        raise RuntimeError(f"backbone contains meta tensors: {meta_names[:20]}")
    nonfinite = _nonfinite_names(backbone)
    if nonfinite:
        raise FloatingPointError(f"backbone contains non-finite tensors: {nonfinite[:20]}")

    report: dict[str, Any] = {
        "schema": "hisine_safe_nt_backbone_load_v1",
        "backbone_path": str(root),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": (
            _sha256(checkpoint) if compute_checkpoint_sha256 else "rank0_only"
        ),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "missing_keys": list(missing),
        "unexpected_keys": list(unexpected),
        "checkpoint_key_format": key_format,
        "rotary_key_count": len(loaded_rotary),
        "rotary_exact_match": True,
        "meta_tensor_count": 0,
        "nonfinite_tensor_count": 0,
    }
    if report_path is not None:
        destination = Path(report_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return backbone, report


@torch.no_grad()
def verify_backbone_forward(
    backbone: torch.nn.Module,
    tokenizer,
    device: torch.device,
    report: dict[str, Any],
    report_path: str | Path | None = None,
) -> None:
    encoded = tokenizer(
        "ACGT" * 64,
        return_tensors="pt",
        truncation=True,
        max_length=64,
    )
    encoded = {name: value.to(device) for name, value in encoded.items()}
    backbone.eval()
    outputs = backbone(**encoded, output_hidden_states=True)
    hidden = outputs.hidden_states[-1]
    if not torch.isfinite(hidden).all().item():
        raise FloatingPointError("safe-load preflight produced non-finite hidden states")
    report["forward_preflight"] = {
        "shape": list(hidden.shape),
        "minimum": float(hidden.min().item()),
        "maximum": float(hidden.max().item()),
        "finite": True,
    }
    if report_path is not None:
        Path(report_path).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
