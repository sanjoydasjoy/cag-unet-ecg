"""Runtime settings shared by every model variant and baseline (WORK_PLAN 2.3, 2.4).

``configs/default.yaml`` is the single source of truth; these dataclass defaults
mirror it so code paths that build a pipeline without a config stay consistent.
Settings are stored in every checkpoint and restored from it at evaluation time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from thesis_pipeline.preprocess.device_filter import DeviceFilterConfig
from thesis_pipeline.preprocess.robust_normalize import DEFAULT_SCALE_FLOOR_MV


@dataclass(frozen=True)
class LossWeights:
    """Stage 7 composite loss weights; identical for M0/M1/M2 (no variant-specific terms)."""

    reconstruction: float = 1.0
    morphology: float = 0.25
    physiology: float = 0.15
    representation: float = 0.05
    stage4_scout: float = 0.25
    pcc: float = 1.0
    # Used only when the reliability head is enabled (supervised by simulator ground truth).
    reliability_lead: float = 0.25
    reliability_electrode: float = 0.25

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "LossWeights":
        if not cfg:
            return cls()
        unknown = set(cfg) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown loss weight keys: {sorted(unknown)}")
        return cls(**{k: float(v) for k, v in cfg.items()})


BACKBONES: tuple[str, ...] = ("v1", "v2")


@dataclass(frozen=True)
class RuntimeSettings:
    mc_passes: int = 5
    stage4_dropout_p: float = 0.15
    scale_floor_mv: float = DEFAULT_SCALE_FLOOR_MV
    reliability_head: bool = False
    backbone: str = "v1"
    d_model: int = 128
    stage4_dilations: tuple[int, int, int] = (1, 16, 64)
    loss_weights: LossWeights = field(default_factory=LossWeights)
    device_filter: DeviceFilterConfig = field(default_factory=DeviceFilterConfig)

    def __post_init__(self) -> None:
        if self.mc_passes < 2:
            raise ValueError("mc_passes must be >= 2 for a variance estimate")
        if self.backbone not in BACKBONES:
            raise ValueError(f"backbone must be one of {BACKBONES}; got {self.backbone!r}")
        if self.d_model <= 0 or self.d_model % 8 != 0:
            raise ValueError("d_model must be a positive multiple of 8 (8 attention heads)")
        if len(self.stage4_dilations) != 3 or min(self.stage4_dilations) < 1:
            raise ValueError("stage4_dilations must be three positive integers")
        if not 0.0 < self.stage4_dropout_p < 1.0:
            raise ValueError("stage4_dropout_p must be in (0, 1)")
        if self.scale_floor_mv <= 0.0:
            raise ValueError("scale_floor_mv must be > 0")

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "RuntimeSettings":
        unc = cfg.get("uncertainty", {}).get("mc_dropout", {})
        pre = cfg.get("preprocess", {})
        model = cfg.get("model", {})
        return cls(
            mc_passes=int(unc.get("n_samples", 5)),
            stage4_dropout_p=float(unc.get("dropout_p", 0.15)),
            scale_floor_mv=float(pre.get("scale_floor_mv", DEFAULT_SCALE_FLOOR_MV)),
            reliability_head=bool(model.get("reliability_head", False)),
            backbone=str(model.get("backbone", "v1")),
            d_model=int(model.get("d_model", 128)),
            stage4_dilations=tuple(int(d) for d in model.get("stage4_dilations", (1, 16, 64))),
            loss_weights=LossWeights.from_dict(cfg.get("loss_weights")),
            device_filter=DeviceFilterConfig.from_dict(pre.get("device_filter")),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuntimeSettings":
        return cls(
            mc_passes=int(data["mc_passes"]),
            stage4_dropout_p=float(data["stage4_dropout_p"]),
            scale_floor_mv=float(data["scale_floor_mv"]),
            reliability_head=bool(data["reliability_head"]),
            backbone=str(data["backbone"]),
            d_model=int(data["d_model"]),
            stage4_dilations=tuple(int(d) for d in data["stage4_dilations"]),
            loss_weights=LossWeights.from_dict(data["loss_weights"]),
            device_filter=DeviceFilterConfig.from_dict(data["device_filter"]),
        )
