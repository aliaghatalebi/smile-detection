import torch
from torch.utils.data import DataLoader

from smile_detection.data.dataset import SmileDataset
from smile_detection.data.transforms import build_eval_transform, build_train_transform


def build_dataloaders(processed_dir, image_size, batch_size, num_workers, seed=42) -> dict[str, DataLoader]:
    train_ds = SmileDataset(processed_dir, "train", build_train_transform(image_size))
    val_ds = SmileDataset(processed_dir, "val", build_eval_transform(image_size))
    test_ds = SmileDataset(processed_dir, "test", build_eval_transform(image_size))

    common = dict(num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    return {
        "train": DataLoader(train_ds, batch_size, shuffle=True, drop_last=True,
                            generator=torch.Generator().manual_seed(seed), **common),
        "val": DataLoader(val_ds, batch_size * 2, shuffle=False, **common),
        "test": DataLoader(test_ds, batch_size * 2, shuffle=False, **common),
    }