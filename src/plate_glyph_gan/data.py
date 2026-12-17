"""Dataset and plate-grouped splitting utilities."""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    """Read and validate a character-crop CSV manifest."""
    manifest_path = Path(path).resolve()
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"image", "label", "plate_id"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"Manifest must contain columns: {', '.join(sorted(required))}"
            )

        rows: list[dict[str, str]] = []
        for line_number, row in enumerate(reader, start=2):
            image = (row.get("image") or "").strip()
            label = (row.get("label") or "").strip()
            plate_id = (row.get("plate_id") or "").strip()
            if not image or not label or not plate_id:
                raise ValueError(
                    f"Manifest line {line_number} has an empty image, label, or plate_id"
                )
            image_path = Path(image)
            if not image_path.is_absolute():
                image_path = manifest_path.parent / image_path
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Image on manifest line {line_number} does not exist: {image_path}"
                )
            rows.append(
                {"image": str(image_path), "label": label, "plate_id": plate_id}
            )

    if not rows:
        raise ValueError(f"Manifest contains no samples: {manifest_path}")
    return rows


def filter_classes(
    rows: Sequence[dict[str, str]],
    min_samples_per_class: int = 10,
) -> tuple[list[dict[str, str]], list[str]]:
    """Remove labels that do not have enough examples for grouped training."""
    if min_samples_per_class < 1:
        raise ValueError("min_samples_per_class must be positive")
    counts = Counter(row["label"] for row in rows)
    excluded = sorted(
        label for label, count in counts.items() if count < min_samples_per_class
    )
    filtered = [row for row in rows if counts[row["label"]] >= min_samples_per_class]
    return filtered, excluded


def split_by_plate(
    rows: Sequence[dict[str, str]], validation_fraction: float = 0.15, seed: int = 42
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Split rows by source plate so crops from a plate cannot leak across sets."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    plate_ids = sorted({row["plate_id"] for row in rows})
    if len(plate_ids) < 2:
        raise ValueError(
            "At least two distinct plate_id values are needed for a grouped split"
        )

    random.Random(seed).shuffle(plate_ids)
    validation_count = min(
        len(plate_ids) - 1, max(1, round(len(plate_ids) * validation_fraction))
    )
    validation_ids = set(plate_ids[:validation_count])
    train_rows = [row for row in rows if row["plate_id"] not in validation_ids]
    validation_rows = [row for row in rows if row["plate_id"] in validation_ids]

    all_labels = {row["label"] for row in rows}
    train_labels = {row["label"] for row in train_rows}
    missing = sorted(all_labels - train_labels)
    if missing:
        raise ValueError(
            "Grouped split leaves these classes out of training: "
            f"{', '.join(missing)}. Add examples from more plates or adjust the manifest."
        )
    return train_rows, validation_rows


class GlyphDataset(Dataset[tuple[torch.Tensor, int]]):
    """Load labeled grayscale glyph crops as tensors in [-1, 1]."""

    def __init__(
        self,
        rows: Sequence[dict[str, str]],
        class_to_idx: dict[str, int],
        image_size: int = 64,
    ) -> None:
        if image_size < 8 or image_size & (image_size - 1):
            raise ValueError("image_size must be a power of two and at least 8")
        self.rows = list(rows)
        self.class_to_idx = class_to_idx
        self.image_size = image_size
        unknown = {row["label"] for row in self.rows} - class_to_idx.keys()
        if unknown:
            raise ValueError(
                f"Labels missing from class_to_idx: {', '.join(sorted(unknown))}"
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        with Image.open(row["image"]) as image:
            image = image.convert("L").resize(
                (self.image_size, self.image_size), Image.Resampling.LANCZOS
            )
            pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
            pixels = pixels.reshape(self.image_size, self.image_size).float()
        pixels = pixels.unsqueeze(0).div(127.5).sub(1.0)
        return pixels, self.class_to_idx[row["label"]]
