"""GENKI-4K: parsing, face crop/alignment, train/val/test split and PyTorch Dataset.

Usage:
    python -m smile_detection.data.dataset --raw-dir data/raw/GENKI-4K --out-dir data/processed
"""
from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from tqdm import tqdm

from smile_detection.vision.face_aligner import AlignerConfig, FaceAligner

logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
LABELS_FILENAME = "labels.txt"
CLASS_NAMES = ("non_smile", "smile")
MANIFEST_NAME = "manifest.csv"


# ------------------------------------------------------------------ image I/O
def read_image(path: Path) -> np.ndarray | None:
    """Unicode-safe imread (cv2.imread fails on non-ASCII paths on Windows)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def write_image(path: Path, image: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


# -------------------------------------------------------------------- parsing
@dataclass(frozen=True)
class GenkiSample:
    image_path: Path
    label: int                      # 1 = smile, 0 = non-smile
    yaw: float | None = None        # head pose (radians), useful for later analysis
    pitch: float | None = None
    roll: float | None = None


def _natural_key(path: Path) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def locate_dataset(raw_dir: Path) -> tuple[Path, list[Path]]:
    """Find labels.txt and the folder that holds the images (searches recursively)."""
    labels = sorted(raw_dir.rglob(LABELS_FILENAME))
    if not labels:
        raise FileNotFoundError(f"'{LABELS_FILENAME}' not found under {raw_dir}")

    by_folder: dict[Path, list[Path]] = {}
    for p in raw_dir.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            by_folder.setdefault(p.parent, []).append(p)
    if not by_folder:
        raise FileNotFoundError(f"No images found under {raw_dir}")

    images = max(by_folder.values(), key=len)       # the folder with most images
    return labels[0], sorted(images, key=_natural_key)


def parse_genki4k(raw_dir: Path) -> list[GenkiSample]:
    """Pair images (natural-sorted) with lines of labels.txt: `smile [yaw pitch roll]`."""
    labels_path, images = locate_dataset(raw_dir)
    rows = [ln.split() for ln in labels_path.read_text().splitlines() if ln.strip()]
    if len(rows) != len(images):
        raise ValueError(f"Label/image count mismatch: {len(rows)} labels vs {len(images)} images")

    samples = []
    for path, row in zip(images, rows):
        label = int(float(row[0]))
        if label not in (0, 1):
            raise ValueError(f"Unexpected label '{row[0]}' for {path.name}")
        pose = [float(v) for v in row[1:4]] if len(row) >= 4 else [None] * 3
        samples.append(GenkiSample(path, label, *pose))
    logger.info("Parsed %d samples (smile ratio: %.3f)", len(samples), np.mean([s.label for s in samples]))
    return samples


# ----------------------------------------------------------------- preprocess
def prepare_dataset(
    raw_dir: Path,
    out_dir: Path,
    output_size: int = 224,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    drop_failed: bool = False,
    preview_count: int = 16,
    align: bool = True,
) -> pd.DataFrame:
    """Crop+align every face, write images and a manifest.csv with a fixed split."""
    samples = parse_genki4k(raw_dir)
    images_out = out_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)

    config = AlignerConfig(
        output_size=output_size,
        static_image_mode=True,
        max_faces=3,                         # pick the largest face if several are found
        haar_fallback=True,
        center_fallback=not drop_failed,
        align=align,
    )

    records: list[dict] = []
    failed: list[str] = []
    previews: list[tuple[np.ndarray, np.ndarray]] = []

    with FaceAligner(config) as aligner:
        for s in tqdm(samples, desc="Cropping & aligning", unit="img"):
            image = read_image(s.image_path)
            faces = aligner.process(image) if image is not None else []
            if not faces:
                failed.append(s.image_path.name)
                continue

            face = faces[0]
            filename = f"{s.image_path.stem}.png"            # lossless: no double JPEG artifacts
            write_image(images_out / filename, face.image)
            records.append({
                "filename": filename,
                "source": s.image_path.name,
                "label": s.label,
                "yaw": s.yaw, "pitch": s.pitch, "roll": s.roll,
                "method": face.method.value,
                "roll_corrected_deg": face.roll_deg,
            })
            if len(previews) < preview_count:
                previews.append((image, face.image))

    if not records:
        raise RuntimeError("No face could be processed. Check the raw data path.")

    df = _assign_splits(pd.DataFrame(records), val_size, test_size, seed)
    df.to_csv(out_dir / MANIFEST_NAME, index=False)
    _save_preview(previews, out_dir / "preview.jpg")
    _save_summary(df, failed, out_dir / "summary.json")
    return df


def _assign_splits(df: pd.DataFrame, val_size: float, test_size: float, seed: int) -> pd.DataFrame:
    """Stratified train/val/test split, fixed by seed (saved so every experiment is comparable)."""
    idx = df.index.to_numpy()
    trainval_idx, test_idx = train_test_split(
        idx, test_size=test_size, stratify=df["label"], random_state=seed
    )
    train_idx, val_idx = train_test_split(
        trainval_idx,
        test_size=val_size / (1.0 - test_size),
        stratify=df.loc[trainval_idx, "label"],
        random_state=seed,
    )
    df = df.copy()
    df.loc[train_idx, "split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.loc[test_idx, "split"] = "test"
    return df


def _save_summary(df: pd.DataFrame, failed: list[str], path: Path) -> None:
    summary = {
        "total_processed": int(len(df)),
        "skipped_files": failed,
        "detection_methods": {k: int(v) for k, v in df["method"].value_counts().items()},
        "split_sizes": {k: int(v) for k, v in df["split"].value_counts().items()},
        "smile_ratio_per_split": {k: round(float(v), 4) for k, v in df.groupby("split")["label"].mean().items()},
    }
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info("Summary:\n%s", json.dumps(summary, indent=2))


def _save_preview(pairs: list[tuple[np.ndarray, np.ndarray]], path: Path, tile: int = 112, cols: int = 8) -> None:
    """Grid: original (top row) vs aligned (bottom row) -- handy for the report video."""
    n = len(pairs) // cols * cols
    if n == 0:
        return
    fit = lambda img: cv2.resize(img, (tile, tile))
    rows = []
    for i in range(0, n, cols):
        group = pairs[i:i + cols]
        rows.append(np.hstack([fit(o) for o, _ in group]))
        rows.append(np.hstack([fit(a) for _, a in group]))
    write_image(path, np.vstack(rows))


# --------------------------------------------------------------- torch Dataset
class SmileDataset(Dataset):
    """Reads the processed manifest and serves (image_tensor, label) pairs."""

    def __init__(self, processed_dir: str | Path, split: str, transform: Callable | None = None) -> None:
        processed_dir = Path(processed_dir)
        manifest = pd.read_csv(processed_dir / MANIFEST_NAME)
        if split not in manifest["split"].unique():
            raise ValueError(f"Unknown split '{split}'. Available: {manifest['split'].unique().tolist()}")

        df = manifest[manifest["split"] == split].reset_index(drop=True)
        self.meta = df                                           # kept for per-pose analysis
        self._files = [processed_dir / "images" / f for f in df["filename"]]
        self._labels = df["label"].to_numpy(dtype=np.float32)
        self.transform = transform

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, index: int):
        image = Image.open(self._files[index]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(self._labels[index])

    @property
    def labels(self) -> np.ndarray:
        return self._labels

    def class_counts(self) -> dict[str, int]:
        positives = int(self._labels.sum())
        return {CLASS_NAMES[0]: len(self) - positives, CLASS_NAMES[1]: positives}


# ------------------------------------------------------------------------ CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Crop & align GENKI-4K faces and build a split manifest.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/GENKI-4K"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drop-failed", action="store_true",
                        help="Skip images where no face is found instead of center-cropping them.")
    parser.add_argument("--no-align", action="store_true", help="Plain crop without alignment (ablation).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    prepare_dataset(args.raw_dir, args.out_dir, args.size, args.val_size, args.test_size,
                    args.seed, args.drop_failed, align=not args.no_align)


if __name__ == "__main__":
    main()