"""Frozen downstream classifier: PTB-XL diagnostic superclasses from a 12-lead ECG (work plan 6.3).

Follows the PTB-XL benchmark of Strodthoff et al. (IEEE JBHI 2021, repository helme/ecg_ptbxl_benchmarking) so that nothing
about the measuring instrument is novel: architecture resnet1d_wang, multi-label BCE, 100 Hz input, global standardization fitted
on the training signals, random 2.5 s windows in training, element-wise maximum over half-overlapping 2.5 s windows at test time,
AdamW with a 1-cycle schedule (lr 0.01, weight decay 0.01, batch 128, 50 epochs), last-epoch weights, macro AUROC as the primary
metric and Fmax as the secondary one.

Two choices differ from the benchmark, both needed for this use: it is trained only on records without annotated noise, and on the
same device-filtered signals that the denoisers receive and output, so that the clean, noisy and denoised conditions share one path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly
from scipy.stats import rankdata
from torch import nn

from thesis_pipeline.data.ptbxl_labels import aggregate_diagnostic_superclass, load_scp_statements

CLASSES: tuple[str, ...] = ("CD", "HYP", "MI", "NORM", "STTC")
DECIMATION = 5  # 500 Hz -> 100 Hz
WINDOW = 250  # 2.5 s at 100 Hz
STRIDE = WINDOW // 2


def superclass_matrix(meta: pd.DataFrame, scp_csv) -> pd.DataFrame:
    """(ecg_id x 5) 0/1 table of diagnostic superclasses: any scp code of the class present, as in the PTB-XL benchmark."""
    agg = load_scp_statements(scp_csv)
    rows = {}
    for ecg_id, codes in meta["scp_codes"].items():
        got = set(aggregate_diagnostic_superclass(codes, agg))
        rows[int(ecg_id)] = [int(c in got) for c in CLASSES]
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(CLASSES))


def to_100hz(x_mv: np.ndarray) -> np.ndarray:
    """(..., T, 12) mV at 500 Hz -> (..., T/5, 12) float32, anti-aliased polyphase decimation."""
    return resample_poly(np.asarray(x_mv, dtype=np.float64), 1, DECIMATION, axis=-2).astype(np.float32)


def _conv(cin: int, cout: int, kernel: int, stride: int = 1) -> nn.Conv1d:
    return nn.Conv1d(cin, cout, kernel, stride=stride, padding=(kernel - 1) // 2, bias=False)


class _BasicBlock(nn.Module):
    """Two convolutions (kernels 5 and 3) with a residual connection, as BasicBlock1d in the benchmark."""

    def __init__(self, planes: int, stride: int) -> None:
        super().__init__()
        self.conv1, self.bn1 = _conv(planes, planes, 5, stride), nn.BatchNorm1d(planes)
        self.conv2, self.bn2 = _conv(planes, planes, 3), nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.down = None if stride == 1 else nn.Sequential(nn.Conv1d(planes, planes, 1, stride=stride, bias=False), nn.BatchNorm1d(planes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + (x if self.down is None else self.down(x)))


class ResNet1dWang(nn.Module):
    """resnet1d_wang of the benchmark: stem kernel 7 stride 1, three blocks of 128 filters, concat pooling, one 128-unit hidden layer."""

    def __init__(self, n_classes: int = len(CLASSES), planes: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(_conv(12, planes, 7), nn.BatchNorm1d(planes), nn.ReLU(inplace=True))
        self.blocks = nn.Sequential(_BasicBlock(planes, 1), _BasicBlock(planes, 2), _BasicBlock(planes, 2))
        self.head = nn.Sequential(nn.BatchNorm1d(2 * planes), nn.Dropout(0.25), nn.Linear(2 * planes, 128), nn.ReLU(inplace=True),
                                  nn.BatchNorm1d(128), nn.Dropout(0.5), nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 12, T) standardized -> (B, classes) logits."""
        h = self.blocks(self.stem(x))
        return self.head(torch.cat([h.amax(dim=-1), h.mean(dim=-1)], dim=1))


def fast_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC for one class; NaN when only one class is present."""
    pos = labels.astype(bool)
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def macro_auroc(probs: np.ndarray, labels: np.ndarray) -> float:
    """Term-centric macro AUROC: mean over the classes that have both positives and negatives."""
    vals = [fast_auroc(probs[:, c], labels[:, c]) for c in range(labels.shape[1])]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def fmax(probs: np.ndarray, labels: np.ndarray, steps: int = 101) -> float:
    """Sample-centric Fmax (CAFA definition, the benchmark's secondary metric): the threshold is optimised on the evaluated set."""
    best = 0.0
    truth = labels.astype(bool)
    n = len(labels)
    for tau in np.linspace(0, 1, steps):
        pred = probs >= tau
        n_pred = pred.sum(axis=1)
        has_pred = n_pred > 0
        if not has_pred.any():
            continue
        tp = (pred & truth).sum(axis=1)
        precision = (tp[has_pred] / n_pred[has_pred]).mean()
        recall = (tp / np.maximum(truth.sum(axis=1), 1)).sum() / n
        if precision + recall > 0:
            best = max(best, float(2 * precision * recall / (precision + recall)))
    return best


class FrozenClassifier:
    """The trained network plus its training standardization; maps (B, T, 12) mV at 500 Hz to (B, 5) probabilities."""

    def __init__(self, model: ResNet1dWang, mean: float, std: float, device: torch.device) -> None:
        self.model, self.mean, self.std, self.device = model.to(device).eval(), float(mean), float(std), device

    def standardize(self, x_100hz: np.ndarray) -> torch.Tensor:
        """(B, T, 12) at 100 Hz -> (B, 12, T) standardized tensor."""
        return torch.from_numpy((x_100hz - self.mean) / self.std).float().transpose(1, 2).to(self.device)

    @torch.no_grad()
    def predict_100hz(self, x_100hz: np.ndarray) -> np.ndarray:
        """Element-wise maximum of the logits over half-overlapping 2.5 s windows."""
        x = self.standardize(x_100hz)
        windows = x.unfold(2, WINDOW, STRIDE)  # (B, 12, W, WINDOW)
        b, c, w, t = windows.shape
        logits = self.model(windows.permute(0, 2, 1, 3).reshape(b * w, c, t)).reshape(b, w, -1)
        return torch.sigmoid(logits.amax(dim=1)).cpu().numpy()

    def predict(self, x_mv: torch.Tensor) -> np.ndarray:
        return self.predict_100hz(to_100hz(x_mv.detach().cpu().numpy()))


def load_classifier(path, device: torch.device) -> FrozenClassifier:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = ResNet1dWang()
    model.load_state_dict(payload["state_dict"])
    return FrozenClassifier(model, payload["mean"], payload["std"], device)
