from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

CLASSIFIER_ARTIFACT_NAME = "downstream_classifier.pkl"


def _load_export(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def _flatten_signals(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 12:
        raise ValueError(f"Expected reconstructed ECG shape (B, T, 12); got {arr.shape}")
    return arr.reshape(arr.shape[0], -1)


def _primary_labels(labels: np.ndarray) -> np.ndarray:
    return np.asarray([str(v).split(";")[0].strip() if ";" in str(v) else str(v).strip() for v in labels], dtype=object)


def _save_confusion_matrix_png(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str], path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.7), max(6, len(labels) * 0.6)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("PTB-XL Diagnostic Superclass Confusion Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _write_predictions_csv(path: Path, record_id: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as fcsv:
        writer = csv.DictWriter(fcsv, fieldnames=["record_id", "y_true", "y_pred"])
        writer.writeheader()
        for rid, truth, pred in zip(record_id.tolist(), y_true.tolist(), y_pred.tolist()):
            writer.writerow({"record_id": int(rid), "y_true": str(truth), "y_pred": str(pred)})


def main() -> None:
    ap = argparse.ArgumentParser(description="Train/evaluate downstream classifier on reconstructed ECG exports")
    ap.add_argument("--mode", choices=["train", "eval"], required=True)
    ap.add_argument("--model", choices=["m0", "m1", "m2", "descod", "cbam", "bandpass"], required=True)
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--data", type=str, required=True, help="Path to <model>_<split>_reconstructed_ecg.npz")
    ap.add_argument("--eval-data", type=str, default=None, help="Required in eval mode if training data is separate")
    ap.add_argument("--artifact-dir", type=str, required=True)
    ap.add_argument("--clinical-space", action="store_true")
    ap.add_argument("--max-iter", type=int, default=1000)
    args = ap.parse_args()

    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / CLASSIFIER_ARTIFACT_NAME

    if args.mode == "train":
        export = _load_export(Path(args.data))
        x = _flatten_signals(export["reconstructed_ecg"])
        y = _primary_labels(np.asarray(export["label"], dtype=object))
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x)
        classifier = LogisticRegression(max_iter=int(args.max_iter), class_weight="balanced", solver="lbfgs")
        classifier.fit(x_scaled, y)
        bundle = {
            "scaler": scaler,
            "classifier": classifier,
            "labels": sorted(np.unique(y).tolist()),
            "input_shape": list(np.asarray(export["reconstructed_ecg"]).shape[1:]),
            "train_split": str(export.get("split", args.split)),
            "label_type": str(export.get("label_type", "diagnostic_primary_superclass")),
        }
        with artifact_path.open("wb") as f:
            pickle.dump(bundle, f)
        preds = classifier.predict(x_scaled)
        metrics = {
            "mode": "train",
            "artifact": str(artifact_path.resolve()),
            "n_samples": int(x.shape[0]),
            "n_classes": int(len(bundle["labels"])),
            "train_split": bundle["train_split"],
            "accuracy": float(accuracy_score(y, preds)),
            "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, preds, average="weighted", zero_division=0)),
        }
        (artifact_dir / "classification_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        _write_predictions_csv(artifact_dir / "classification_predictions.csv", np.asarray(export["record_id"]), y, preds)
        _save_confusion_matrix_png(y, preds, bundle["labels"], artifact_dir / "confusion_matrix.png")
        print(json.dumps(metrics, indent=2))
        return

    if not artifact_path.exists():
        raise SystemExit(f"Classifier artifact not found: {artifact_path}")
    with artifact_path.open("rb") as f:
        bundle = pickle.load(f)

    eval_path = Path(args.eval_data) if args.eval_data else Path(args.data)
    export = _load_export(eval_path)
    x = _flatten_signals(export["reconstructed_ecg"])
    y_true = _primary_labels(np.asarray(export["label"], dtype=object))
    scaler = bundle["scaler"]
    classifier = bundle["classifier"]
    x_scaled = scaler.transform(x)
    y_pred = classifier.predict(x_scaled)

    labels_sorted = list(bundle.get("labels", sorted(np.unique(np.concatenate([y_true, y_pred])).tolist())))
    metrics = {
        "mode": "eval",
        "artifact": str(artifact_path.resolve()),
        "data": str(eval_path.resolve()),
        "n_samples": int(x.shape[0]),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "input_space": "clinical" if bool(args.clinical_space) else "stage3_normalized",
        "input_source": "reconstructed_ecg",
        "label_type": str(export.get("label_type", "diagnostic_primary_superclass")),
    }
    metrics["classification_report"] = classification_report(y_true, y_pred, labels=labels_sorted, zero_division=0, output_dict=True)
    (artifact_dir / "classification_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _write_predictions_csv(artifact_dir / "classification_predictions.csv", np.asarray(export["record_id"]), y_true, y_pred)
    _save_confusion_matrix_png(y_true, y_pred, labels_sorted, artifact_dir / "confusion_matrix.png")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
