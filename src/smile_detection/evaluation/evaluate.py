import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_curve
from torch.utils.data import DataLoader

from smile_detection.data.dataset import CLASS_NAMES, SmileDataset
from smile_detection.data.transforms import build_eval_transform
from smile_detection.models.factory import build_model
from smile_detection.training.metrics import compute_metrics, find_best_threshold
from smile_detection.training.trainer import predict

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_checkpoint(path: Path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model({**ckpt["config"]["model"], "pretrained": False})
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval(), ckpt


def evaluate_checkpoint(ckpt_path: Path, processed_dir: Path, out_dir: Path, num_workers: int = 4) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(ckpt_path, device)
    size = ckpt["config"]["data"]["image_size"]
    out_dir.mkdir(parents=True, exist_ok=True)

    def loader_for(split: str):
        ds = SmileDataset(processed_dir, split, build_eval_transform(size))
        return ds, DataLoader(ds, batch_size=64, shuffle=False, num_workers=num_workers)

    _, val_loader = loader_for("val")
    test_ds, test_loader = loader_for("test")
    val_probs, val_labels = predict(model, val_loader, device)
    probs, labels = predict(model, test_loader, device)

    thr = find_best_threshold(val_labels, val_probs)          # chosen on val, never on test
    report = {
        "checkpoint": str(ckpt_path),
        "test_at_0.5": compute_metrics(labels, probs, 0.5),
        "val_tuned_threshold": thr,
        "test_at_tuned_threshold": compute_metrics(labels, probs, thr),
        "accuracy_by_head_yaw": _accuracy_by_yaw(test_ds, probs, labels, thr),
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    _plot_confusion(labels, probs >= 0.5, out_dir / "confusion_matrix.png")
    _plot_roc(labels, probs, report["test_at_0.5"]["roc_auc"], out_dir / "roc_curve.png")
    return report


def _accuracy_by_yaw(ds: SmileDataset, probs, labels, thr) -> dict:
    yaw_deg = np.degrees(np.abs(ds.meta["yaw"].to_numpy(dtype=float)))
    bins = pd.cut(yaw_deg, [-0.1, 10, 20, 90], labels=["<10deg", "10-20deg", ">20deg"])
    correct = (probs >= thr) == labels.astype(bool)
    stats = pd.Series(correct).groupby(bins, observed=True).agg(["mean", "count"])
    return {str(k): {"accuracy": float(r["mean"]), "n": int(r["count"])} for k, r in stats.iterrows()}


def _plot_confusion(y_true, y_pred, path: Path) -> None:
    cm = confusion_matrix(y_true.astype(int), y_pred.astype(int))
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
           xlabel="Predicted", ylabel="True", title="Confusion matrix (test)")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=14)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_roc(y_true, probs, auc: float, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y_true.astype(int), probs)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}"); ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)