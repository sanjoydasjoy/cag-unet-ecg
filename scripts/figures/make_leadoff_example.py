"""Simulate the lead-off example of the paper: the left-arm electrode detached on clean PTB-XL record 10.

The seed is the first one from 100 that detaches only LA with high severity in the first 2.5 s. Both signals are stored after
the device filter. Needs PTB-XL (see data/README.md). Writes outputs/figures/leadoff_example.npz; the arrays used in the paper
are in results/figure_data/leadoff_example.npz.

  python scripts/figures/make_leadoff_example.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from cagunet.config import load_config  # noqa: E402
from cagunet.corruption_electrode.engine import ElectrodeCorruptionEngine  # noqa: E402
from cagunet.data.ptbxl import load_ptbxl_metadata, read_clean_ecg_time_lead  # noqa: E402
from cagunet.preprocess.device_filter import DeviceFilterConfig, apply_device_filter  # noqa: E402

ECG_ID, FS, LA = 10, 500, 1


def main() -> None:
    cfg, paths = load_config()
    flt = DeviceFilterConfig.from_dict(cfg["preprocess"]["device_filter"])
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)
    raw, _ = read_clean_ecg_time_lead(paths.ptbxl_root / meta.loc[ECG_ID, "filename_hr"], expected_fs=FS)
    raw = raw.astype(np.float64)
    clean = apply_device_filter(raw, FS, flt).astype(np.float64)

    electrode = copy.deepcopy(cfg["corruption"]["electrode"])
    electrode.update(components={"motion": False, "emg": False, "baseline": False, "powerline": False},
                     lead_off={"enabled": True, "prob": 1.0, "rail_mv": 5.0}, reversal={"enabled": False},
                     snr_calibration=None, snr_db_range=[60, 60])
    for seed in range(100, 1100):
        engine = ElectrodeCorruptionEngine(fs_hz=FS, noise_pools_dir=paths.noise_pools_dir, rng=np.random.default_rng(seed),
                                           noise_split="val")
        noisy, info = engine.apply(raw, electrode)
        if info["lead_off_electrodes"] == ["LA"] and info["electrode_severity"][: int(2.5 * FS), LA].max() > 0.9:
            break
    else:
        raise RuntimeError("no seed with a single left-arm lead-off found")
    noisy = apply_device_filter(np.asarray(noisy, np.float64), FS, flt)
    out = _ROOT / "outputs" / "figures" / "leadoff_example.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ecg_id=ECG_ID, seed=seed, clean=clean.astype(np.float32), leadoff_y=noisy.astype(np.float32))
    print(f"seed {seed}; wrote {out}")


if __name__ == "__main__":
    main()
