"""Prepare glyph crops and a manifest from Pascal-VOC XML annotations."""

from __future__ import annotations

import argparse
import csv
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image


def prepare(
    source_dirs: list[str | Path],
    output_dir: str | Path,
    manifest_name: str = "characters.csv",
) -> tuple[Path, Counter[str], dict[str, int]]:
    destination = Path(output_dir)
    crops_dir = destination / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / manifest_name

    counts: Counter[str] = Counter()
    stats = {
        "xml_files": 0,
        "missing_images": 0,
        "invalid_boxes": 0,
        "crops": 0,
    }
    rows: list[dict[str, str]] = []

    for source_name in source_dirs:
        source_dir = Path(source_name)
        if not source_dir.is_dir():
            raise ValueError(f"Source directory does not exist: {source_dir}")

        for xml_path in sorted(source_dir.glob("*.xml")):
            stats["xml_files"] += 1
            image_path = xml_path.with_suffix(".jpg")
            if not image_path.is_file():
                stats["missing_images"] += 1
                continue

            root = ET.parse(xml_path).getroot()
            with Image.open(image_path) as image:
                width, height = image.size
                for object_index, obj in enumerate(root.findall("object")):
                    label = (obj.findtext("name") or "").strip()
                    box = obj.find("bndbox")
                    if not label or box is None:
                        stats["invalid_boxes"] += 1
                        continue

                    try:
                        xmin = int(float(box.findtext("xmin", "0")))
                        ymin = int(float(box.findtext("ymin", "0")))
                        xmax = int(float(box.findtext("xmax", "0")))
                        ymax = int(float(box.findtext("ymax", "0")))
                    except (TypeError, ValueError):
                        stats["invalid_boxes"] += 1
                        continue

                    if xmin >= xmax or ymin >= ymax:
                        stats["invalid_boxes"] += 1
                        continue

                    xmin = max(0, xmin)
                    ymin = max(0, ymin)
                    xmax = min(width, xmax)
                    ymax = min(height, ymax)
                    if xmin >= xmax or ymin >= ymax:
                        stats["invalid_boxes"] += 1
                        continue

                    crop_width = xmax - xmin
                    crop_height = ymax - ymin
                    margin_x = max(1, round(crop_width * 0.05))
                    margin_y = max(1, round(crop_height * 0.05))
                    crop = image.crop(
                        (
                            max(0, xmin - margin_x),
                            max(0, ymin - margin_y),
                            min(width, xmax + margin_x),
                            min(height, ymax + margin_y),
                        )
                    )

                    plate_id = f"{source_dir.name}:{xml_path.stem}"
                    crop_name = f"{source_dir.name}_{xml_path.stem}_{object_index:03d}_{label}.png"
                    crop_path = (crops_dir / crop_name).resolve()
                    crop.convert("L").save(crop_path)
                    rows.append(
                        {
                            "image": crop_path.relative_to(
                                destination.resolve()
                            ).as_posix(),
                            "label": label,
                            "plate_id": plate_id,
                        }
                    )
                    counts[label] += 1
                    stats["crops"] += 1

    destination.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "label", "plate_id"])
        writer.writeheader()
        writer.writerows(rows)

    return manifest_path, counts, stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        action="append",
        required=True,
        help="Directory containing JPEG and matching Pascal-VOC XML files",
    )
    parser.add_argument("--output", default="data")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        manifest_path, counts, stats = prepare(args.source_dir, args.output)
    except (ValueError, ET.ParseError) as error:
        raise SystemExit(str(error)) from error

    print(f"Manifest: {manifest_path}")
    print(
        "XML files={xml_files} missing_images={missing_images} "
        "invalid_boxes={invalid_boxes} crops={crops}".format(**stats)
    )
    print("Classes:")
    for label, count in sorted(counts.items()):
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()
