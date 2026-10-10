"""Simulator realism analysis against real noisy recordings (WORK_PLAN 3.9).

Noise cannot be observed directly in a real recording, so the same estimator is applied to every record, real or
synthetic: residual = ECG minus its beat-synchronous median template. Because the estimator is identical, its biases
(template variability leaking into the residual) cancel in the real-vs-synthetic comparison. Only amplitude-invariant
features enter the discriminator, and synthetic records are severity-matched to the real ones by histogram matching of
the estimated residual SNR, so the test asks whether *structure* (spectrum, inter-lead correlation, quality indices,
limb-lead consistency) is realistic, not whether the noise is as loud.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sp_signal

from thesis_pipeline.corruption_electrode.lead_matrix import independent_lead_indices
from thesis_pipeline.evaluation.lead_consistency import lead_consistency_residuals

BANDS_HZ: tuple[tuple[float, float], ...] = ((0.5, 2.0), (2.0, 5.0), (5.0, 15.0), (15.0, 40.0), (40.0, 100.0))
FEATURE_NAMES: tuple[str, ...] = (
    *(f"logfrac_{lo:g}_{hi:g}Hz" for lo, hi in BANDS_HZ),
    "psqi",
    "bsqi",
    "corr_limb",
    "corr_chest",
    "corr_cross",
    "limb_inconsistency",
)
TEMPLATE_LEN = 400


def detect_beats(ecg: np.ndarray, fs: float) -> np.ndarray:
    """QRS-energy beat detection on the 8 independent leads (band-pass 5-25 Hz, summed energy)."""
    x = np.asarray(ecg, np.float64)[:, list(independent_lead_indices())]
    sos = sp_signal.butter(2, [5.0, 25.0], btype="bandpass", fs=fs, output="sos")
    energy = np.sum(sp_signal.sosfiltfilt(sos, x, axis=0) ** 2, axis=1)
    win = max(1, int(0.08 * fs))
    energy = np.convolve(energy, np.ones(win) / win, mode="same")
    height = 0.35 * np.percentile(energy, 98)
    peaks, _ = sp_signal.find_peaks(energy, distance=int(0.3 * fs), height=height)
    return peaks


@dataclass(frozen=True)
class ResidualResult:
    residual: np.ndarray  # (Tc, 12)
    ecg: np.ndarray  # (Tc, 12) matching crop
    n_beats: int


def beat_residual(ecg: np.ndarray, fs: float, min_beats: int = 6) -> ResidualResult | None:
    """ECG minus its median beat template (beats time-normalised to a common length). None if too few beats."""
    x = np.asarray(ecg, np.float64)
    peaks = detect_beats(x, fs)
    if len(peaks) < min_beats:
        return None
    mids = ((peaks[:-1] + peaks[1:]) // 2).astype(int)  # boundaries between consecutive beats
    segments = [(int(mids[k]), int(mids[k + 1])) for k in range(len(mids) - 1)]
    segments = [(a, b) for a, b in segments if b - a >= int(0.25 * fs)]
    if len(segments) < min_beats - 2:
        return None
    grid = np.linspace(0.0, 1.0, TEMPLATE_LEN)
    stack = np.empty((len(segments), TEMPLATE_LEN, x.shape[1]))
    for k, (a, b) in enumerate(segments):
        src = np.linspace(0.0, 1.0, b - a)
        for c in range(x.shape[1]):
            stack[k, :, c] = np.interp(grid, src, x[a:b, c])
    template = np.median(stack, axis=0)
    start, end = segments[0][0], segments[-1][1]
    residual = np.empty((end - start, x.shape[1]))
    for a, b in segments:
        src = np.linspace(0.0, 1.0, b - a)
        for c in range(x.shape[1]):
            residual[a - start : b - start, c] = x[a:b, c] - np.interp(src, grid, template[:, c])
    return ResidualResult(residual=residual, ecg=x[start:end], n_beats=len(segments))


def _band_power(psd: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    sel = (freqs >= lo) & (freqs < hi)
    return np.trapezoid(psd[sel], freqs[sel], axis=0)


def residual_features(result: ResidualResult, fs: float) -> dict[str, float]:
    """Amplitude-invariant structure features plus the (separately reported) residual SNR."""
    r, x = result.residual, result.ecg
    nper = min(2048, r.shape[0])  # >= 0.25 Hz resolution so the 0.5-1 Hz baseline band spans several bins
    freqs, psd = sp_signal.welch(r, fs=fs, nperseg=nper, axis=0)
    total = _band_power(psd, freqs, 0.5, 100.0) + 1e-18
    feats: dict[str, float] = {}
    for lo, hi in BANDS_HZ:
        feats[f"logfrac_{lo:g}_{hi:g}Hz"] = float(np.mean(np.log10(_band_power(psd, freqs, lo, hi) / total + 1e-12)))
    feats["psqi"] = float(np.median(_band_power(psd, freqs, 5, 15) / (_band_power(psd, freqs, 5, 40) + 1e-18)))
    feats["bsqi"] = float(np.median(_band_power(psd, freqs, 0.5, 1.0) / (_band_power(psd, freqs, 0.5, 40) + 1e-18)))
    corr = np.nan_to_num(np.corrcoef(r.T), nan=0.0)
    limb, chest = slice(0, 6), slice(6, 12)
    off = lambda m: float(np.mean(np.abs(m[~np.eye(m.shape[0], dtype=bool)])))  # noqa: E731
    feats["corr_limb"] = off(corr[limb, limb])
    feats["corr_chest"] = off(corr[chest, chest])
    feats["corr_cross"] = float(np.mean(np.abs(corr[limb, chest])))
    rms = float(np.sqrt(np.mean(r**2))) + 1e-12
    feats["limb_inconsistency"] = float(lead_consistency_residuals(r)["mean_rms"] / rms)
    feats["residual_snr_db"] = float(10 * np.log10((np.mean(x**2) + 1e-18) / (np.mean(r**2) + 1e-18)))
    return feats


def mean_correlation_matrix(residuals: list[np.ndarray]) -> np.ndarray:
    mats = [np.nan_to_num(np.corrcoef(r.T), nan=0.0) for r in residuals]
    return np.mean(mats, axis=0)


def mean_psd(residuals: list[np.ndarray], fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Average normalised PSD (shape-only: each record's PSD is divided by its total 0.5-100 Hz power)."""
    freqs = None
    acc = []
    for r in residuals:
        f, p = sp_signal.welch(r, fs=fs, nperseg=min(1024, r.shape[0]), axis=0)
        total = _band_power(p, f, 0.5, 100.0) + 1e-18
        acc.append(np.mean(p / total, axis=1))
        freqs = f
    n = min(len(a) for a in acc)
    return freqs[:n], np.mean([a[:n] for a in acc], axis=0)


def severity_match(
    real_snr: np.ndarray, synth_snr: np.ndarray, rng: np.random.Generator, n_bins: int = 8
) -> tuple[np.ndarray, np.ndarray]:
    """Indices (into real, into synth) with equal counts per residual-SNR bin (bins = real quantiles)."""
    edges = np.quantile(real_snr, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    real_idx: list[int] = []
    synth_idx: list[int] = []
    for b in range(n_bins):
        r = np.where((real_snr >= edges[b]) & (real_snr < edges[b + 1]))[0]
        s = np.where((synth_snr >= edges[b]) & (synth_snr < edges[b + 1]))[0]
        k = min(len(r), len(s))
        if k == 0:
            continue
        real_idx.extend(rng.choice(r, k, replace=False).tolist())
        synth_idx.extend(rng.choice(s, k, replace=False).tolist())
    return np.asarray(real_idx, int), np.asarray(synth_idx, int)


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50) -> np.ndarray:
    xb = np.hstack([x, np.ones((len(x), 1))])
    w = np.zeros(xb.shape[1])
    reg = l2 * np.eye(xb.shape[1])
    reg[-1, -1] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(xb @ w, -30, 30)))
        grad = xb.T @ (p - y) + reg @ w
        hess = xb.T @ (xb * (p * (1 - p))[:, None]) + reg + 1e-9 * np.eye(xb.shape[1])
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def discriminator_auc(real: np.ndarray, synth: np.ndarray, rng: np.random.Generator, folds: int = 5) -> float:
    """Cross-validated AUC of a logistic-regression real-vs-synthetic classifier. 0.5 = indistinguishable."""
    x = np.vstack([real, synth])
    y = np.concatenate([np.ones(len(real)), np.zeros(len(synth))])
    perm = rng.permutation(len(x))
    x, y = x[perm], y[perm]
    scores = np.zeros(len(x))
    parts = np.array_split(np.arange(len(x)), folds)
    for k in range(folds):
        test = parts[k]
        train = np.concatenate([parts[j] for j in range(folds) if j != k])
        mu, sd = x[train].mean(0), x[train].std(0) + 1e-9
        w = _fit_logistic((x[train] - mu) / sd, y[train])
        xb = np.hstack([(x[test] - mu) / sd, np.ones((len(test), 1))])
        scores[test] = xb @ w
    return _auc(scores, y)


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    grid = np.sort(np.concatenate([a, b]))
    cdf_a = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))
