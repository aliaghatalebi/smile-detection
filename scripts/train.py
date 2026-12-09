import argparse
import logging
from pathlib import Path

import torch
import yaml

from smile_detection.data.datamodule import build_dataloaders
from smile_detection.models.factory import build_model
from smile_detection.training.seed import seed_everything
from smile_detection.training.trainer import Trainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    cfg = yaml.safe_load(args.config.read_text())
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Model: {cfg['model']['name']}")

    d = cfg["data"]
    loaders = build_dataloaders(d["processed_dir"], d["image_size"], d["batch_size"], d["num_workers"], cfg["seed"])
    model = build_model(cfg["model"])
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    run = cfg["run_name"]
    Trainer(model, loaders, cfg, device, Path("outputs/checkpoints") / run, Path("outputs/logs") / run).fit()


if __name__ == "__main__":
    main()