"""Compare checkpoints on the test split (bootstrap CI) and evaluate a probability-averaging ensemble."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from smile_detection.data.dataset import SmileDataset
from smile_detection.data.transforms import build_eval_transform
from smile_detection.evaluation.evaluate import load_checkpoint
from smile_detection.training.metrics import compute_metrics
from smile_detection.training.trainer import predict


def test_probs(ckpt_path: Path, processed_dir: Path, device):
    model, ckpt = load_checkpoint(ckpt_path, device)
    size = ckpt["config"]["data"]["image_size"]
    ds = SmileDataset(processed_dir, "test", build_eval_transform(size))
    return predict(model, DataLoader(ds, batch_size=64, shuffle=False, num_workers=2), device)


def bootstrap_ci(y, p, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    correct = ((p >= 0.5) == y.astype(bool)).astype(float)
    accs = [correct[rng.integers(0, len(y), len(y))].mean() for _ in range(n)]
    return np.percentile(accs, [2.5, 97.5])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    probs, labels = {}, None
    for path in args.checkpoints:
        probs[path.parent.name], labels = test_probs(path, args.processed_dir, device)
    names = list(probs)
    probs["ensemble"] = np.mean([probs[n] for n in names], axis=0)

    for name, p in probs.items():
        m = compute_metrics(labels, p)
        lo, hi = bootstrap_ci(labels, p)
        print(f"{name:14s} acc {m['accuracy']:.4f} [95% CI {lo:.4f}-{hi:.4f}] "
              f"f1 {m['f1']:.4f} auc {m['roc_auc']:.4f}")

    if len(names) >= 2:
        disagree = int(((probs[names[0]] >= 0.5) != (probs[names[1]] >= 0.5)).sum())
        print(f"\nThe first two models disagree on {disagree} of {len(labels)} test images")


if __name__ == "__main__":
    main()