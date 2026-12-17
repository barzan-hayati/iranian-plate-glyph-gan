import csv

import pytest
import torch
from PIL import Image

from plate_glyph_gan.data import (
    GlyphDataset,
    filter_classes,
    read_manifest,
    split_by_plate,
)


def _row(path: str, label: str, plate_id: str) -> dict[str, str]:
    return {"image": path, "label": label, "plate_id": plate_id}


def test_split_by_plate_never_leaks_source_plate() -> None:
    rows = [
        _row("a.png", "ب", "p1"),
        _row("b.png", "ب", "p2"),
        _row("c.png", "۲", "p3"),
        _row("d.png", "۲", "p4"),
    ]

    train, validation = split_by_plate(rows, validation_fraction=0.5, seed=3)

    assert {row["plate_id"] for row in train}.isdisjoint(
        {row["plate_id"] for row in validation}
    )
    assert {row["label"] for row in train} == {"ب", "۲"}


def test_group_split_rejects_class_absent_from_training() -> None:
    rows = [_row("a.png", "ب", "p1"), _row("b.png", "۲", "p2")]

    with pytest.raises(ValueError, match="leaves these classes out of training"):
        split_by_plate(rows, validation_fraction=0.5, seed=1)


def test_manifest_resolves_relative_images_and_dataset_normalizes(tmp_path) -> None:
    image_path = tmp_path / "glyph.png"
    Image.new("L", (20, 12), color=255).save(image_path)
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "label", "plate_id"])
        writer.writeheader()
        writer.writerow({"image": image_path.name, "label": "ب", "plate_id": "p1"})

    rows = read_manifest(manifest_path)
    image, label = GlyphDataset(rows, {"ب": 0})[0]

    assert image.shape == (1, 64, 64)
    assert label == 0
    assert torch.allclose(image, torch.ones_like(image))


def test_filter_classes_removes_rare_labels() -> None:
    rows = [
        _row("a.png", "ب", "p1"),
        _row("b.png", "ب", "p2"),
        _row("c.png", "پ", "p3"),
    ]

    filtered, excluded = filter_classes(rows, min_samples_per_class=2)

    assert {row["label"] for row in filtered} == {"ب"}
    assert excluded == ["پ"]
