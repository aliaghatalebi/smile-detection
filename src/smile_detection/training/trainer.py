import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from smile_detection.training.metrics import compute_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)


@torch.no_grad()
def predict(model, loader, device, amp: bool = True):
    """Return (probabilities, labels) as numpy arrays."""
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(x).squeeze(1)
        probs.append(torch.sigmoid(logits.float()).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


class Trainer:
    def __init__(self, model, loaders, cfg: dict, device, ckpt_dir: Path, log_dir: Path) -> None:
        t = cfg["train"]
        self.model, self.loaders, self.cfg, self.device = model.to(device), loaders, cfg, device
        self.ckpt_dir, self.log_dir = Path(ckpt_dir), Path(log_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.epochs, self.patience = t["epochs"], t["patience"]
        self.smoothing = t.get("label_smoothing", 0.0)
        self.use_amp = t.get("amp", True) and device.type == "cuda"
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer, max_lr=t["lr"], epochs=self.epochs,
            steps_per_epoch=len(loaders["train"]), pct_start=0.15,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def fit(self) -> Path:
        best_acc, bad_epochs, history = -1.0, 0, []
        best_path = self.ckpt_dir / "best.pt"

        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(epoch)
            probs, labels = predict(self.model, self.loaders["val"], self.device, self.use_amp)
            val = compute_metrics(labels, probs)
            history.append({"epoch": epoch, "train_loss": train_loss,
                            **{f"val_{k}": v for k, v in val.items()}})
            tqdm.write(f"epoch {epoch:02d} | train_loss {train_loss:.4f} | val_loss {val['loss']:.4f} "
                       f"| val_acc {val['accuracy']:.4f} | val_f1 {val['f1']:.4f} | val_auc {val['roc_auc']:.4f}")

            if val["accuracy"] > best_acc + 1e-4:
                best_acc, bad_epochs = val["accuracy"], 0
                torch.save({"model_state": self.model.state_dict(), "config": self.cfg,
                            "epoch": epoch, "val_metrics": val, "threshold": 0.5}, best_path)
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    tqdm.write(f"Early stopping at epoch {epoch}.")
                    break

        df = pd.DataFrame(history)
        df.to_csv(self.log_dir / "history.csv", index=False)
        self._plot(df)
        logger.info("Best val accuracy: %.4f -> %s", best_acc, best_path)
        return best_path

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        total, count = 0.0, 0
        for x, y in tqdm(self.loaders["train"], desc=f"epoch {epoch}", leave=False):
            x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
            target = y * (1 - self.smoothing) + 0.5 * self.smoothing
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, enabled=self.use_amp):
                logits = self.model(x).squeeze(1)
            loss = self.criterion(logits.float(), target)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            total += loss.item() * x.size(0)
            count += x.size(0)
        return total / count

    def _plot(self, df: pd.DataFrame) -> None:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(df["epoch"], df["train_loss"], label="train")
        axes[0].plot(df["epoch"], df["val_loss"], label="val")
        axes[0].set(title="Loss", xlabel="epoch"); axes[0].legend()
        axes[1].plot(df["epoch"], df["val_accuracy"], label="val acc")
        axes[1].plot(df["epoch"], df["val_f1"], label="val F1")
        axes[1].set(title="Validation metrics", xlabel="epoch"); axes[1].legend()
        fig.tight_layout()
        fig.savefig(self.log_dir / "curves.png", dpi=150)
        plt.close(fig)