from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import wfdb

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from cagunet.config import load_config  # noqa: E402


def _resample_1d(x: np.ndarray, src_fs: float, dst_fs: float) -> np.ndarray:
    if int(round(src_fs)) == int(round(dst_fs)):
        return np.asarray(x, dtype=np.float32)

    n_src = int(x.shape[0])
    duration_s = (n_src - 1) / float(src_fs)
    n_dst = int(round(duration_s * float(dst_fs))) + 1

    t_src = np.linspace(0.0, duration_s, num=n_src, endpoint=True)
    t_dst = np.linspace(0.0, duration_s, num=n_dst, endpoint=True)
    y = np.interp(t_dst, t_src, np.asarray(x, dtype=np.float64))
    return y.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert raw PhysioNet NSTDB records into .npy noise pools"
    )
    ap.add_argument(
        "--nstdb-root",
        type=str,
        default="data/nstdb_raw",
        help="Path to raw NSTDB folder containing bw/em/ma records",
    )
    ap.add_argument("--target-fs", type=float, default=500.0)
    ap.add_argument(
        "--out-root",
        type=str,
        default=None,
        help="Optional output root (defaults to configured noise_pools_dir)",
    )
    args = ap.parse_args()

    _, paths = load_config()

    nstdb_root = Path(args.nstdb_root).resolve()
    if not nstdb_root.exists():
        raise FileNotFoundError(f"NSTDB root not found: {nstdb_root}")

    out_root = Path(args.out_root) if args.out_root else paths.noise_pools_dir
    out_base = (out_root / "nstdb" / f"fs{int(round(args.target_fs))}").resolve()

    print(f"nstdb_root={nstdb_root}")
    print(f"output_base={out_base}")

    for kind in ("bw", "ma", "em"):
        record_base = nstdb_root / kind
        if not (record_base.with_suffix(".dat").exists() and record_base.with_suffix(".hea").exists()):
            raise FileNotFoundError(
                f"Missing raw record files for '{kind}' under {nstdb_root}"
            )

        signal, fields = wfdb.rdsamp(str(record_base))
        src_fs = float(fields["fs"])

        if signal.ndim == 1:
            channels = [signal]
        else:
            channels = [signal[:, c] for c in range(signal.shape[1])]

        target_dir = out_base / kind
        target_dir.mkdir(parents=True, exist_ok=True)

        for cidx, channel in enumerate(channels):
            out_arr = _resample_1d(np.asarray(channel), src_fs=src_fs, dst_fs=float(args.target_fs))
            out_path = target_dir / f"{kind}_ch{cidx}_fs{int(round(args.target_fs))}.npy"
            np.save(out_path, out_arr)
            print(
                f"wrote={out_path} src_fs={src_fs} target_fs={args.target_fs} "
                f"samples={out_arr.shape[0]}"
            )

    print("done=1")


if __name__ == "__main__":
    main()
