"""Qualitative examples for the paper, chosen by fixed rules (never by how good they look), from the test split.

Electrode arm (exact test conditions: test split, batch size 8, base seed 42, as eval_cross_arm on Kaggle): the records whose
input artifact severity is closest to the 50th and the 90th percentile of the test set (cross_test.csv, R3 seed 0 rows).
The reproduced input RMSE is checked against cross_test.csv.
Real noise (realnoise_test): among records with 2-6 annotated noisy leads, the ones at the median and the 90th percentile of the input's beat residual.
Models: electrode-trained R3 (m2_rel) and U-Net, seed 0. Arrays are saved to paper/figures/examples_data.npz for plotting.

  python scripts/paper/make_examples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from thesis_pipeline.config import load_config  # noqa: E402
from thesis_pipeline.data.ptbxl import load_ptbxl_metadata  # noqa: E402
from thesis_pipeline.data.splits import select_split_metadata  # noqa: E402
from thesis_pipeline.evaluation.denoisers import load_denoiser  # noqa: E402
from thesis_pipeline.experiment.baff_batching import iter_ordered_batches  # noqa: E402
from thesis_pipeline.pipeline.runtime_graph import FailureAwarePhysioPipelineTorch  # noqa: E402
from thesis_pipeline.pipeline.runtime_settings import RuntimeSettings  # noqa: E402
from thesis_pipeline.pipeline.stage2_ops import stage2_config_for  # noqa: E402
from thesis_pipeline.training.device import apply_determinism  # noqa: E402
from thesis_pipeline.training.trainer import batch_seed  # noqa: E402

DS = _ROOT.parent
TEST = DS / "kaggle_results" / "kaggle_eval_test" / "eval"
CK = _ROOT / "digitization" / "private" / "bd_ckpt" / "runs"
OUT = DS / "paper" / "figures" / "examples_data.npz"


def main() -> None:
    apply_determinism(seed=42, deterministic_algorithms=True)
    torch.set_num_threads(2)
    cfg, paths = load_config()
    dev = torch.device("cpu")
    cross = pd.read_csv(TEST / "cross_test.csv", usecols=["checkpoint", "eval_arm", "ecg_id", "in_rmse_mv", "out_rmse_mv", "sev_mean"])
    r3 = cross[(cross.checkpoint == "m2_rel_electrode_u1_w128_conv_s0") & (cross.eval_arm == "electrode")].set_index("ecg_id")
    picks = {}
    for q in (50, 90):
        target = np.percentile(r3.sev_mean, q)
        picks[int((r3.sev_mean - target).abs().idxmin())] = q
    print("electrode picks", picks, flush=True)
    models = {"R3": load_denoiser(CK / "m2_rel_electrode_u1_w128_conv_s0" / "best_model.pt", noise_pools_dir=paths.noise_pools_dir, device=dev),
              "U-Net": load_denoiser(CK / "unet12_electrode_conv_s0" / "best_model.pt", noise_pools_dir=paths.noise_pools_dir, device=dev)}
    graph = FailureAwarePhysioPipelineTorch(fs_hz=500.0, noise_pools_dir=paths.noise_pools_dir, device=dev, model_variant="m0",
                                            settings=RuntimeSettings.from_config(cfg))
    meta = load_ptbxl_metadata(paths.ptbxl_database_csv)
    df = select_split_metadata(meta, paths.splits_dir, "test")
    save: dict[str, np.ndarray] = {}
    found = 0
    with torch.no_grad():
        for batch in iter_ordered_batches(df, split_name="test", ptbxl_root=paths.ptbxl_root, fs=500, batch_size=8, base_seed=42,
                                          mode="electrode", stage2_config=stage2_config_for(cfg, "electrode")):
            ids = [int(i) for i in batch["ecg_ids"]]
            hit = [j for j, i in enumerate(ids) if i in picks]
            if not hit:
                continue
            clean = batch["clean_ecg"].float()
            clean_mv, _s2, clean_norm, stage3, med, scale, gt = graph._stage2_stage3(
                clean=clean, mode="electrode", seed=batch_seed(batch), stage2_config=batch.get("stage2_config"),
                noise_split=str(batch["noise_split"]), return_gt=True)
            bs = batch_seed(batch)
            mc = int(bs[0]) if isinstance(bs, list) else int(bs)
            noisy = (stage3 * scale + med).numpy()
            outs, rels = {}, {}
            for k, m in models.items():
                torch.manual_seed(mc)
                recon, rel = m.run(stage3, clean_norm)
                outs[k] = (recon * scale + med).numpy()
                rels[k] = None if rel is None else rel.numpy()
            for j in hit:
                i = ids[j]
                tag = f"el{picks[i]}"
                in_rmse = float(np.sqrt(((noisy[j] - clean_mv[j].numpy()) ** 2).mean()))
                print(f"{tag} ecg {i}: input RMSE {in_rmse:.5f} (table {r3.loc[i, 'in_rmse_mv']:.5f}); R3 "
                      f"{np.sqrt(((outs['R3'][j] - clean_mv[j].numpy()) ** 2).mean()):.5f} (table {r3.loc[i, 'out_rmse_mv']:.5f})", flush=True)
                save[f"{tag}_id"] = np.array(i)
                save[f"{tag}_clean"], save[f"{tag}_noisy"] = clean_mv[j].numpy(), noisy[j]
                save[f"{tag}_r3"], save[f"{tag}_unet"] = outs["R3"][j], outs["U-Net"][j]
                save[f"{tag}_sev"] = torch.as_tensor(gt["lead"])[j].float().mean(0).numpy()
                if rels["R3"] is not None:
                    save[f"{tag}_rel"] = rels["R3"][j]
                found += 1
            if found == len(picks):
                break
    # real noise
    real = pd.read_csv(TEST / "real_test.csv")
    flags = [c for c in real.columns if c.startswith("noisy_")]
    inp = real[real.checkpoint == "input"].copy()
    inp["n_noisy"] = inp[flags].sum(1)
    cand = inp[(inp.n_noisy >= 2) & (inp.n_noisy <= 6)]
    rdf = select_split_metadata(meta, paths.splits_dir, "realnoise_test")
    for qtag, qq in (("real", 50), ("real90", 90)):
        target = np.percentile(cand.beat_residual_mv, qq)
        rid = int(cand.iloc[(cand.beat_residual_mv - target).abs().argsort().iloc[0]].ecg_id)
        print(qtag, "pick", rid, flush=True)
        for batch in iter_ordered_batches(rdf.loc[[rid]], split_name="realnoise_test", ptbxl_root=paths.ptbxl_root, fs=500, batch_size=1,
                                          base_seed=0, mode="baseline", stage2_config=None):
            x = batch["clean_ecg"].float()
            _obs, stage3, med, scale = graph.prepare_real_input(x, apply_filter=True)
            save[f"{qtag}_id"] = np.array(rid)
            save[f"{qtag}_noisy"] = (stage3 * scale + med)[0].numpy()
            with torch.no_grad():
                for k, m in models.items():
                    torch.manual_seed(0)
                    recon, rel = m.run(stage3, None)
                    save[f"{qtag}_{k.lower().replace('-', '')}"] = (recon * scale + med)[0].numpy()
                    if k == "R3" and rel is not None:
                        save[f"{qtag}_rel"] = rel[0].numpy()
            save[f"{qtag}_flags"] = cand.set_index("ecg_id").loc[rid, flags].to_numpy(int)
            break
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **save)
    print("saved", sorted(save), flush=True)


if __name__ == "__main__":
    main()
