"""Run Open-ECG-Digitizer (Stenhede et al., npj Digit Med 2026; third_party/, CC BY-SA 4.0) on flattened sheets, locally, CPU only.

Keeps only the signals, never the tool's plots, because those would copy the patient header into new files. A watchdog stops the process when free
memory runs low, so that it cannot freeze a machine with little memory. Finished sheets are skipped, so it can be stopped and started again. Run from the tool's
folder with its environment:
  cd third_party/Open-ECG-Digitizer
  ../oed_env/Scripts/python ../../scripts/run_open_digitizer.py --dir ../../private/sheets --out ../../data/signals_oed [--files IMG_4900 IMG_5024]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import psutil
import torch
from PIL import Image

# src.utils imports ray only for training; a stub avoids installing it for inference
_ray, _tune = types.ModuleType("ray"), types.ModuleType("ray.tune")
_tune.Stopper = object
_ray.tune = _tune
sys.modules.setdefault("ray", _ray)
sys.modules.setdefault("ray.tune", _tune)
sys.path.insert(0, os.getcwd())

from src.config.default import get_cfg  # noqa: E402
from src.utils import import_class_from_path  # noqa: E402

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
COLUMNS = ["file", "seconds", "peak_rss_mb", "layout", "matching_cost", "is_flipped", "n_points", "coverage", "error"]
LAYOUTS_YML = "src/config/lead_layouts_all.yml"


def watchdog(limit_mb: int) -> None:
    def run() -> None:
        while True:
            free = psutil.virtual_memory().available // 10**6
            if free < limit_mb:
                print(f"{time.strftime('%H:%M:%S')} WATCHDOG: only {free} MB free (limit {limit_mb}), stopping before the computer freezes", flush=True)
                os._exit(3)
            time.sleep(0.5)

    threading.Thread(target=run, daemon=True).start()


class TiledSegmentation(torch.nn.Module):
    """Runs the segmentation network on overlapping tiles and blends them, in place of one pass over the whole sheet.

    The network was trained on 1024 px crops and needs far more memory than a desktop machine has for a whole 3000 px sheet. Resolution is unchanged.
    This is a deviation from the published way of running the tool and has to be reported with the results."""

    def __init__(self, net: torch.nn.Module, tile: int, overlap: int) -> None:
        super().__init__()
        self.net, self.tile, self.overlap = net, tile, overlap

    def _starts(self, size: int) -> list[int]:
        if size <= self.tile:
            return [0]
        step = self.tile - self.overlap
        starts = list(range(0, size - self.tile, step)) + [size - self.tile]
        return starts

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        _, _, h, w = image.shape
        tile_h, tile_w = min(h, self.tile), min(w, self.tile)
        wy = torch.hann_window(tile_h + 2, periodic=False)[1:-1]
        wx = torch.hann_window(tile_w + 2, periodic=False)[1:-1]
        weight = (wy[:, None] * wx[None, :]).float()
        total, norm = None, torch.zeros((h, w), dtype=torch.float32)
        for y in self._starts(h):
            for x in self._starts(w):
                out = self.net(image[:, :, y : y + tile_h, x : x + tile_w])
                if total is None:
                    total = torch.zeros((1, out.shape[1], h, w), dtype=torch.float32)
                total[:, :, y : y + tile_h, x : x + tile_w] += out * weight
                norm[y : y + tile_h, x : x + tile_w] += weight
                del out
        return total / norm.clamp_min(1e-6)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--resample", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--trace-stages", action="store_true")
    ap.add_argument("--layout-report", default=None, help="digitize_report.csv: restrict the tool to the layout found there")
    ap.add_argument("--granularity", type=int, default=25, help="Cropper line count (tool default 80): masks scale with it; the sheets are already flattened")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=128)
    ap.add_argument("--min-free-mb", type=int, default=350)
    args = ap.parse_args()
    watchdog(args.min_free_mb)
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg = get_cfg("src/config/inference_wrapper.yml")
    cfg.defrost()
    cfg.MODEL.KWARGS.device = "cpu"
    cfg.MODEL.KWARGS.resample_size = args.resample
    cfg.MODEL.KWARGS.config.CROPPER.KWARGS.granularity = args.granularity
    li = cfg.MODEL.KWARGS.config.LAYOUT_IDENTIFIER
    li.config_path = LAYOUTS_YML
    li.KWARGS.device = "cpu"
    li.KWARGS.possibly_flipped = False  # the sheets were already turned upright
    print("loading model ...", flush=True)
    model = import_class_from_path(cfg.MODEL.class_path)(**cfg.MODEL.KWARGS)
    model.segmentation_model = TiledSegmentation(model.segmentation_model, args.tile, args.overlap)
    model.identifier.unet = TiledSegmentation(model.identifier.unet, args.tile, args.overlap)  # the lead-name network, same reason
    if args.trace_stages:
        for name in ("segmentation_model", "perspective_detector", "cropper", "pixel_size_finder", "signal_extractor", "identifier", "layout_identifier"):
            stage = getattr(model, name, None)
            if isinstance(stage, torch.nn.Module) or callable(stage):
                original = stage.forward if isinstance(stage, torch.nn.Module) else stage

                def traced(*a, _orig=original, _name=name, **k):  # type: ignore[no-untyped-def]
                    t0, f0 = time.perf_counter(), psutil.virtual_memory().available // 10**6
                    r = _orig(*a, **k)
                    print(f"  {_name}: {time.perf_counter() - t0:.1f}s, free {f0} -> {psutil.virtual_memory().available // 10**6} MB", flush=True)
                    return r

                if isinstance(stage, torch.nn.Module):
                    stage.forward = traced
                else:
                    setattr(model, name, traced)
    print("loaded; free MB", psutil.virtual_memory().available // 10**6, flush=True)

    report = out / "oed_report.csv"
    done = set()
    if report.exists():
        with report.open(newline="", encoding="utf-8") as fh:
            done = {r["file"] for r in csv.DictReader(fh)}
    new_report = not report.exists()
    files = sorted(Path(args.dir).glob("*.jpg"))
    if args.files:
        files = [f for f in files if f.stem in set(args.files)]
    # the layout our own detector found (pulse width, ink density) narrows the tool's choice: it confused 12x1 sheets with 6x1 limb-lead sheets
    hint: dict[str, str] = {}
    if args.layout_report:
        with open(args.layout_report, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                hint[r["file"]] = "standard_12x1" if r["layout"] == "12x1" else "standard_3x4_with_r1"
    proc = psutil.Process()
    with report.open("a", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new_report:
            wr.writeheader()
        for i, f in enumerate(files, 1):
            if f.stem in done:
                continue
            t0 = time.perf_counter()
            row = {"file": f.stem, "layout": "", "matching_cost": "", "is_flipped": "", "n_points": "", "coverage": "", "error": ""}
            try:
                arr = np.asarray(Image.open(f).convert("RGB")).copy()
                image = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
                del arr
                with torch.no_grad():
                    got = model(image, layout_should_include_substring=hint.get(f.stem))
                signal = got.get("signal", {})
                canonical = signal.get("canonical_lines") if isinstance(signal, dict) else None
                if canonical is None:
                    raise RuntimeError("no signal returned")
                data = canonical.squeeze().cpu().numpy().astype(np.float32) / 1000.0  # uV -> mV
                rows = signal.get("lines")  # every printed row in page order, the rhythm strip last on a 3x4+1 sheet
                rows = np.zeros((0, 0), np.float32) if rows is None else rows.squeeze(0).cpu().numpy().astype(np.float32) / 1000.0 if rows.dim() == 3 else rows.cpu().numpy().astype(np.float32) / 1000.0
                np.savez_compressed(out / f"{f.stem}.npz", signals=data.T, rows=rows, leads=np.array(LEADS[: data.shape[0]]), layout=str(got.get("layout_name", "")))
                row.update(layout=got.get("layout_name", ""), matching_cost=round(float(signal.get("layout_matching_cost", float("nan"))), 3),
                           is_flipped=got.get("is_flipped", ""), n_points=data.shape[1], coverage=round(float(np.isfinite(data).mean()), 3))
                del got, signal, canonical, data, image
            except Exception as exc:  # noqa: BLE001 - one bad sheet must not stop the batch, and it is reported
                row["error"] = f"{type(exc).__name__}: {str(exc)[:150]}"
            row["seconds"] = round(time.perf_counter() - t0, 1)
            row["peak_rss_mb"] = proc.memory_info().rss // 10**6
            wr.writerow(row)
            fh.flush()
            print(f"{time.strftime('%H:%M:%S')} free {psutil.virtual_memory().available // 10**6} MB | {i}/{len(files)} {f.stem} {row['seconds']}s rss {row['peak_rss_mb']} MB layout={row['layout']} cost={row['matching_cost']} cover={row['coverage']} {row['error']}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
