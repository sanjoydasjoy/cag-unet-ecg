"""Save the trace probability map of Open-ECG-Digitizer's segmentation network for each sheet (no layout stage, no signal extraction).

Why: on EDAN SE-12 sheets the published tool fails at its layout stage, while our classical trace mask fails on dark or unevenly lit
grids. The network separates trace from grid well, so its map replaces our mask and our own row finder and joint 12-row tracker do
the rest (src/ecgdig/trace.py, mask_override). Maps are written as 8-bit PNG in the frame of the flattened sheet (resized back to it),
into private/ because they are derived from the original photos. Run from the tool's folder with its environment:

  cd third_party/Open-ECG-Digitizer
  ../oed_env/Scripts/python ../../scripts/oed_signal_masks.py --dir "../../../../ECG CROPPED" --out ../../private/oed_masks --files IMG_5078
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from PIL import Image

_ray, _tune = types.ModuleType("ray"), types.ModuleType("ray.tune")
_tune.Stopper = object
_ray.tune = _tune
sys.modules.setdefault("ray", _ray)
sys.modules.setdefault("ray.tune", _tune)
sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_open_digitizer import TiledSegmentation, watchdog  # noqa: E402
from src.config.default import get_cfg  # noqa: E402
from src.utils import import_class_from_path  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", nargs="*", default=None)
    ap.add_argument("--long-side", type=int, default=2400, help="the sheet is resized so its long side has this many pixels")
    ap.add_argument("--tile", type=int, default=384)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--min-free-mb", type=int, default=250)
    args = ap.parse_args()
    watchdog(args.min_free_mb)
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = get_cfg("src/config/inference_wrapper.yml")
    seg_cfg = cfg.MODEL.KWARGS.config.SEGMENTATION_MODEL
    net = import_class_from_path(seg_cfg.class_path)(**seg_cfg.KWARGS)
    state = torch.load(seg_cfg.weight_path, map_location="cpu", weights_only=True)
    if isinstance(state, tuple):
        state = state[0]
    net.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in state.items()})
    net = TiledSegmentation(net.eval(), args.tile, args.overlap)
    signal_class = 2  # InferenceWrapper default
    files = sorted(Path(args.dir).glob("*.jpg"))
    if args.files:
        files = [f for f in files if f.stem in set(args.files)]
    for f in files:
        dest = out / f"{f.stem}.png"
        if dest.exists():
            continue
        t0 = time.perf_counter()
        im = Image.open(f).convert("RGB")
        w, h = im.size
        s = args.long_side / max(w, h)
        x = torch.from_numpy(np.asarray(im.resize((round(w * s), round(h * s)), Image.BILINEAR))).permute(2, 0, 1).unsqueeze(0).float()
        x = (x - x.min()) / (x.max() - x.min())
        with torch.no_grad():
            prob = torch.softmax(net(x), dim=1)[:, [signal_class]]
            prob = F.interpolate(prob, size=(h, w), mode="bilinear", align_corners=False)
        Image.fromarray((prob.squeeze().numpy() * 255).clip(0, 255).astype(np.uint8)).save(dest)
        print(f"{time.strftime('%H:%M:%S')} {f.stem} {time.perf_counter() - t0:.1f}s free {psutil.virtual_memory().available // 10**6} MB", flush=True)
        del x, prob


if __name__ == "__main__":
    main()
