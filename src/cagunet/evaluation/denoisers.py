"""One interface for every denoiser that is evaluated (proposed M-models and trained baselines).

``load_denoiser(best_model.pt)`` inspects the checkpoint and returns a :class:`LoadedDenoiser` whose ``run(stage3)``
maps the Stage 3 (filtered, reference-free normalized) input to the normalized reconstruction, plus the lead
reliability map when the model has a reliability head. All models therefore receive the identical input.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

BASELINE_TRAINABLE: tuple[str, ...] = ("unet12", "unet12_rel", "cbam_dae")


def build_baseline_module(model_type: str, widths: tuple[int, ...] | None = None) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Fresh baseline network operating on (B, T, 12) Stage 3 tensors, plus metadata stored in its checkpoint."""
    if model_type == "unet12":
        from cagunet.baselines.unet12.model import DEFAULT_WIDTHS, UNet12

        w = tuple(int(v) for v in (widths or DEFAULT_WIDTHS))
        return UNet12(widths=w), {"arch": "UNet12", "widths": list(w)}
    if model_type == "unet12_rel":
        from cagunet.baselines.unet12.model import DEFAULT_WIDTHS, UNet12Reliability

        w = tuple(int(v) for v in (widths or DEFAULT_WIDTHS))
        return UNet12Reliability(widths=w), {"arch": "UNet12Reliability", "widths": list(w)}
    if model_type == "cbam_dae":
        from cagunet.baselines.cbam_dae.model import CbamDaeFullRecord

        return CbamDaeFullRecord(), {"arch": "CBAMDAE_full_record", "segment_length": 512}
    raise ValueError(f"Unknown baseline '{model_type}'. Expected one of {BASELINE_TRAINABLE}.")


@dataclass
class LoadedDenoiser:
    name: str  # run folder name
    label: str  # m0 / m0_rel / m1_rel / m2_rel / unet12 / cbam_dae
    kind: str  # "proposed" or "baseline"
    train_arm: str
    run: Callable[[torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor | None]]
    has_reliability: bool


def _label_for_m_model(variant: str, reliability_head: bool) -> str:
    return f"{variant}_rel" if reliability_head else variant


def load_denoiser(path: Path, *, noise_pools_dir: Path, device: torch.device) -> LoadedDenoiser:
    path = Path(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    name = path.parent.name
    if "model_variant" in payload:
        from cagunet.training.model_loading import build_trainer_from_checkpoint

        trainer, payload = build_trainer_from_checkpoint(path, noise_pools_dir=noise_pools_dir, device=device)
        snap = payload.get("config_snapshot") or {}
        settings = trainer.runtime_graph.settings
        graph, head = trainer.runtime_graph, trainer.model

        def run_m(stage3: torch.Tensor, clean_norm: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
            s4, _s5, _latent, recon = graph._stages_4_to_6(stage3, head, clean_norm)
            return recon["reconstructed_tensor"], getattr(s4, "reliability_lead", None)

        return LoadedDenoiser(
            name=name,
            label=_label_for_m_model(str(payload["model_variant"]), bool(settings.reliability_head)),
            kind="proposed",
            train_arm=str(snap.get("train_arm", "unknown")),
            run=run_m,
            has_reliability=bool(settings.reliability_head),
        )
    model_type = payload.get("model_type") or {"UNet12": "unet12"}.get(str(payload.get("arch")))
    if model_type not in BASELINE_TRAINABLE:
        raise RuntimeError(f"{path}: not a recognised checkpoint (no model_variant / model_type).")
    module, _meta = build_baseline_module(model_type, tuple(payload["widths"]) if "widths" in payload else None)
    module.load_state_dict(payload["model_state"])
    module = module.to(device).eval()

    has_rel = hasattr(module, "forward_with_reliability")

    def run_b(stage3: torch.Tensor, clean_norm: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if has_rel:
            recon, lead_logits, _electrode_logits = module.forward_with_reliability(stage3)
            return recon.float(), torch.sigmoid(lead_logits.float())
        return module(stage3).float(), None

    return LoadedDenoiser(
        name=name, label=model_type, kind="baseline", train_arm=str(payload.get("mode", "unknown")), run=run_b,
        has_reliability=has_rel,
    )


def _epochs_done(ckpt: Path) -> int:
    """Epochs completed by the run a checkpoint belongs to (from its sibling run_summary.json; 0 if unknown)."""
    import json

    summary = Path(ckpt).parent / "run_summary.json"
    try:
        return int(json.loads(summary.read_text(encoding="utf-8")).get("epochs_completed", 0))
    except (OSError, ValueError):
        return 0


def collect_checkpoints(roots: list[Path] | list[str], require: str | None = None) -> list[Path]:
    """best_model.pt under all roots, one per run folder name (a run reachable through two inputs is used once).

    ``require``: keep only run folders whose name contains this tag (e.g. "_conv_" = train-to-convergence protocol).
    """
    by_name: dict[str, Path] = {}
    for root in roots:
        for ck in find_checkpoints(Path(root)):
            if require and require not in ck.parent.name:
                continue
            if ck.parent.name in by_name:
                keep = by_name[ck.parent.name]
                if _epochs_done(ck) > _epochs_done(keep):
                    print(f"duplicate run: using the more-trained copy {ck} (not {keep})", flush=True)
                    by_name[ck.parent.name] = ck
                else:
                    print(f"duplicate run skipped: {ck} (keeping {keep})", flush=True)
                continue
            by_name[ck.parent.name] = ck
    if not by_name:
        raise FileNotFoundError(f"No checkpoints under {list(roots)} matching {require!r}")
    return [by_name[k] for k in sorted(by_name)]


def find_checkpoints(root: Path) -> list[Path]:
    """best_model.pt of every run folder under ``root``, sorted for a stable order."""
    found = sorted(Path(root).rglob("best_model.pt"))
    if not found:
        raise FileNotFoundError(f"No best_model.pt found under {root}")
    return found
