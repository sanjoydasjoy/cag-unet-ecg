from __future__ import annotations

from typing import Any


def _fmt(value: Any, *, digits: int = 4) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return "nan"


def print_epoch_summary(epoch: int, total_epochs: int, metrics: dict, duration_sec: float) -> None:
    """Print one structured scientific summary block per epoch."""
    print("====================================================", flush=True)
    print(f"=== Epoch {int(epoch)}/{int(total_epochs)} DONE ({float(duration_sec):.1f}s) ===", flush=True)
    print("====================================================", flush=True)
    print("", flush=True)

    print("[LOSS]", flush=True)
    print(f"Train Loss      : {_fmt(metrics.get('train_loss_total'))}", flush=True)
    print(f"Val Loss        : {_fmt(metrics.get('val_loss_total'))}", flush=True)
    print("", flush=True)

    print("[SIGNAL METRICS]", flush=True)
    print(f"PCC             : {_fmt(metrics.get('val_pcc'))}", flush=True)
    print(f"RMSE            : {_fmt(metrics.get('val_rmse'))}", flush=True)
    print(f"PRD             : {_fmt(metrics.get('val_prd'))}", flush=True)
    print(f"MAE             : {_fmt(metrics.get('val_mae'))}", flush=True)
    print(f"SNR Imp         : {_fmt(metrics.get('val_snr_imp'))}", flush=True)
    print("", flush=True)

    print("[MORPHOLOGY]", flush=True)
    print(f"PR Error (ms)   : {_fmt(metrics.get('val_pr_error_ms'))}", flush=True)
    print(f"QRS Error (ms)  : {_fmt(metrics.get('val_qrs_error_ms'))}", flush=True)
    print(f"QT Error (ms)   : {_fmt(metrics.get('val_qt_error_ms'))}", flush=True)
    print(f"QTc Error (ms)  : {_fmt(metrics.get('val_qtc_error_ms'))}", flush=True)
    print(f"Beat Coverage   : {_fmt(metrics.get('val_beat_coverage_ratio'))}", flush=True)
    print(f"Morph Success   : {_fmt(metrics.get('val_morphology_success_rate'))}", flush=True)
    print("", flush=True)

    print("[FIDUCIAL]", flush=True)
    print(f"R Peak Error    : {_fmt(metrics.get('val_r_peak_timing_error_ms'))}", flush=True)
    print(f"Amp Error       : {_fmt(metrics.get('val_r_peak_amplitude_error'))}", flush=True)
    print(f"Fiducial PCC    : {_fmt(metrics.get('val_fiducial_pcc'))}", flush=True)
    print(f"Fid Success     : {_fmt(metrics.get('val_fiducial_success_rate'))}", flush=True)
    print("", flush=True)

    print("[FREQUENCY]", flush=True)
    print(f"PSD Similarity  : {_fmt(metrics.get('val_psd_similarity'))}", flush=True)
    print(f"Spectral Dist   : {_fmt(metrics.get('val_spectral_distance'))}", flush=True)
    print(f"Freq Success    : {_fmt(metrics.get('val_frequency_success_rate'))}", flush=True)
    print("", flush=True)

    print("[ROBUSTNESS]", flush=True)
    print(f"Skipped Train   : {_fmt(metrics.get('train_skipped_batches'), digits=0)}", flush=True)
    print(f"Skipped Val     : {_fmt(metrics.get('val_skipped_batches'), digits=0)}", flush=True)
