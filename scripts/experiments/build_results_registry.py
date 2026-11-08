"""One table of every finished training run, built from the run_summary.json files in the downloaded Kaggle outputs.

Why: results must be recoverable at any time without re-reading logs. Every run that has a run_summary.json under the
given root is listed with model, training noise, seed, epochs, stop reason and best validation RMSE. When the same run
name occurs in several folders (a run continued by a tail notebook), the copy with the most epochs is the current one and
the others are marked superseded. Evaluation reports found next to the runs are listed too.

  python scripts/experiments/build_results_registry.py --root ../kaggle_results --out docs/RESULTS_REGISTRY.md
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path


def collect(root: Path) -> list[dict]:
    rows = []
    for f in sorted(root.rglob("run_summary.json")):
        if "ecg_thesis" in f.parts:
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        run_dir = f.parent
        name = s.get("run_id", run_dir.name)
        model = s.get("model_type") or ("m2_rel" if name.startswith("m2_rel") else name.split("_")[0] if not name.startswith("m") else name.split("_")[0])
        if s.get("model_variant"):
            model = s["model_variant"] + ("_rel" if "_rel_" in name else "")
        rows.append({
            "run": name, "model": model, "train_arm": s.get("train_arm", s.get("mode", "?")), "seed": s.get("base_seed", "?"),
            "epochs": int(s.get("epochs_completed", 0)), "stop": s.get("stop_reason", "?"), "converged": s.get("converged", False),
            "val_rmse_mv": float(s.get("best_val_rmse_mv", float("nan"))),
            "folder": str(run_dir.relative_to(root)).replace("\\", "/"),
            "best_ckpt": (run_dir / "best_model.pt").exists(), "tail": s.get("stop_reason") == "anneal_tail",
            "pilot": "_conv_" not in name,
        })
    by_name: dict[str, list[dict]] = {}
    for r in rows:
        by_name.setdefault(r["run"], []).append(r)
    for group in by_name.values():
        newest = max(group, key=lambda r: r["epochs"])
        for r in group:
            r["superseded"] = r is not newest
    return rows


def render(rows: list[dict], root: Path) -> str:
    out = [f"# Results registry (generated {date.today().isoformat()} by scripts/experiments/build_results_registry.py)", "",
           "Validation RMSE in mV (seed 0 unless a seed column says otherwise). `tail` = the final low-LR phase was applied "
           ". Superseded rows are older copies of a run that was continued later. Pilot rows (no `_conv_`) "
           "are not used for any reported result.", ""]
    for title, sel in (("Final-protocol runs (`_conv_`), current copies", lambda r: not r["pilot"] and not r["superseded"]),
                       ("Superseded copies (kept for history)", lambda r: not r["pilot"] and r["superseded"]),
                       ("Pilot runs (model selection / 6-epoch pilots)", lambda r: r["pilot"])):
        part = sorted((r for r in rows if sel(r)), key=lambda r: (r["train_arm"], r["model"], r["seed"]))
        if not part:
            continue
        out += [f"## {title}", "", "| run | model | trained on | seed | epochs | stop | tail | best val RMSE | checkpoint | folder |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in part:
            out.append(f"| {r['run']} | {r['model']} | {r['train_arm']} | {r['seed']} | {r['epochs']} | {r['stop']} | "
                       f"{'yes' if r['tail'] else 'no'} | {r['val_rmse_mv']:.5f} | {'yes' if r['best_ckpt'] else 'deleted'} | {r['folder']} |")
        out.append("")
    reports = sorted(p for p in root.rglob("report_*.md") if "ecg_thesis" not in p.parts)
    if reports:
        out += ["## Evaluation reports", ""] + [f"- `{str(p.relative_to(root)).replace(chr(92), '/')}`" for p in reports] + [""]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    rows = collect(root)
    Path(args.out).write_text(render(rows, root), encoding="utf-8")
    print(f"{len(rows)} runs -> {args.out}")


if __name__ == "__main__":
    main()
