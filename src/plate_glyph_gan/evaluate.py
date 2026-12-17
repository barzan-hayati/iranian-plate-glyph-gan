"""Compare generated glyphs with held-out real crops using an independent CNN."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from plate_glyph_gan.data import (
    GlyphDataset,
    filter_classes,
    read_manifest,
    split_by_plate,
)
from plate_glyph_gan.generate import load_generator


class GlyphClassifier(nn.Module):
    """Independent real-data classifier used to check glyph identity."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def _accuracy_by_class(
    predicted: Sequence[int],
    expected: Sequence[int],
    num_classes: int,
) -> tuple[int, int, dict[int, tuple[int, int]]]:
    correct_by_class = [0] * num_classes
    total_by_class = [0] * num_classes
    for prediction, target in zip(predicted, expected, strict=True):
        total_by_class[target] += 1
        correct_by_class[target] += int(prediction == target)
    correct = sum(correct_by_class)
    total = sum(total_by_class)
    per_class = {
        index: (correct_by_class[index], total_by_class[index])
        for index in range(num_classes)
    }
    return correct, total, per_class


def _evaluate_real(
    model: GlyphClassifier,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict[int, tuple[int, int]]:
    model.eval()
    predictions: list[int] = []
    expected: list[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            expected.extend(labels.tolist())
    return _accuracy_by_class(predictions, expected, num_classes)[2]


def _to_pil(tensor: torch.Tensor) -> Image.Image:
    pixels = tensor.detach().cpu().squeeze(0).add(1).mul(127.5).clamp(0, 255).byte()
    return Image.frombytes(
        "L", (pixels.shape[1], pixels.shape[0]), bytes(pixels.flatten().tolist())
    )


def evaluate(
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    output_dir: str | Path,
    *,
    labels: Sequence[str] | None = None,
    samples_per_class: int = 32,
    real_examples: int = 8,
    classifier_epochs: int = 10,
    batch_size: int = 128,
    workers: int = 0,
    min_samples_per_class: int = 10,
    validation_fraction: float = 0.15,
    seed: int = 42,
    device_name: str | None = None,
) -> dict[str, object]:
    if (
        samples_per_class < 1
        or real_examples < 1
        or classifier_epochs < 1
        or batch_size < 1
    ):
        raise ValueError(
            "sample counts, classifier epochs, and batch size must be positive"
        )
    if workers < 0:
        raise ValueError("workers must not be negative")

    device = torch.device(
        device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    all_rows = read_manifest(manifest_path)
    rows, _ = filter_classes(all_rows, min_samples_per_class)
    if not rows:
        raise ValueError("No manifest samples remain after filtering rare classes")
    train_rows, validation_rows = split_by_plate(rows, validation_fraction, seed)

    generator, generator_classes, latent_dim = load_generator(checkpoint_path, device)
    manifest_classes = sorted({row["label"] for row in rows})
    if generator_classes != manifest_classes:
        raise ValueError(
            "Checkpoint classes do not match manifest classes after filtering. "
            "Use the same manifest, min-samples-per-class, and training split vocabulary."
        )

    if labels is None:
        selected_labels = generator_classes
    else:
        selected_labels = list(dict.fromkeys(labels))
        unknown = sorted(set(selected_labels) - set(generator_classes))
        if unknown:
            raise ValueError(f"Unknown requested labels: {', '.join(unknown)}")
        if not selected_labels:
            raise ValueError("Select at least one label")

    class_to_idx = {label: index for index, label in enumerate(generator_classes)}
    train_data = GlyphDataset(train_rows, class_to_idx)
    validation_data = GlyphDataset(validation_rows, class_to_idx)
    class_counts = Counter(class_to_idx[row["label"]] for row in train_rows)
    sample_weights = [
        1.0 / class_counts[class_to_idx[row["label"]]] for row in train_rows
    ]
    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=len(train_rows),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )

    classifier = GlyphClassifier(len(generator_classes)).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()
    for epoch in range(1, classifier_epochs + 1):
        classifier.train()
        loss_sum = 0.0
        batches = 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(classifier(images), targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
            batches += 1
        print(
            f"classifier_epoch={epoch}/{classifier_epochs} loss={loss_sum / max(batches, 1):.4f}"
        )

    real_per_class = _evaluate_real(
        classifier, validation_loader, device, len(generator_classes)
    )

    destination = Path(output_dir)
    generated_dir = destination / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    generated_per_class: dict[int, tuple[int, int]] = {}
    generated_images: dict[str, list[Image.Image]] = {}
    generated_predictions: list[int] = []
    generated_targets: list[int] = []

    classifier.eval()
    for label in selected_labels:
        class_index = class_to_idx[label]
        class_dir = generated_dir / f"class_{class_index:03d}"
        class_dir.mkdir(parents=True, exist_ok=True)
        class_images: list[Image.Image] = []
        class_predictions: list[int] = []
        for start in range(0, samples_per_class, batch_size):
            current_count = min(batch_size, samples_per_class - start)
            noise = torch.randn(current_count, latent_dim, generator=rng, device=device)
            class_labels = torch.full(
                (current_count,), class_index, dtype=torch.long, device=device
            )
            with torch.inference_mode():
                generated = generator(noise, class_labels)
                logits = classifier(generated)
            for offset, image_tensor in enumerate(generated):
                sample_index = start + offset
                image = _to_pil(image_tensor)
                image.save(class_dir / f"{sample_index:05d}.png")
                if sample_index < real_examples:
                    class_images.append(image)
            predictions = logits.argmax(dim=1).cpu().tolist()
            class_predictions.extend(predictions)
            generated_predictions.extend(predictions)
            generated_targets.extend([class_index] * current_count)
        generated_per_class[class_index] = _accuracy_by_class(
            class_predictions,
            [class_index] * samples_per_class,
            len(generator_classes),
        )[2][class_index]
        generated_images[label] = class_images

    destination.mkdir(parents=True, exist_ok=True)
    with (destination / "class_mapping.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=["class_id", "label"])
        writer.writeheader()
        writer.writerows(
            {"class_id": index, "label": label}
            for index, label in enumerate(generator_classes)
        )

    real_by_label: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in validation_rows:
        real_by_label[row["label"]].append(row)
    selection_rng = random.Random(seed)
    tile_size = 96
    gap = 6
    visual_samples = min(real_examples, samples_per_class)
    label_width = 110
    header_height = 28
    grid = Image.new(
        "RGB",
        (
            label_width + (2 * visual_samples) * (tile_size + gap) + gap,
            header_height + len(selected_labels) * (tile_size + 2 * gap),
        ),
        "white",
    )
    draw = ImageDraw.Draw(grid)
    draw.text((label_width + gap, 6), "REAL (held-out)", fill="black")
    draw.text(
        (label_width + gap + visual_samples * (tile_size + gap), 6),
        "GENERATED",
        fill="black",
    )
    for row_index, label in enumerate(selected_labels):
        y = header_height + row_index * (tile_size + 2 * gap)
        draw.text((gap, y + gap), f"class {class_to_idx[label]:03d}", fill="black")
        real_samples = real_by_label[label]
        selection_rng.shuffle(real_samples)
        for sample_index, row in enumerate(real_samples[:visual_samples]):
            with Image.open(row["image"]) as image:
                real_image = image.convert("L").resize(
                    (tile_size, tile_size), Image.Resampling.LANCZOS
                )
            x = label_width + gap + sample_index * (tile_size + gap)
            grid.paste(real_image.convert("RGB"), (x, y + gap))
        for sample_index, image in enumerate(generated_images[label]):
            x = label_width + gap + (visual_samples + sample_index) * (tile_size + gap)
            grid.paste(
                image.resize((tile_size, tile_size)).convert("RGB"), (x, y + gap)
            )
    grid.save(destination / "comparison.png")

    real_correct = sum(correct for correct, _ in real_per_class.values())
    real_total = sum(total for _, total in real_per_class.values())
    real_class_accuracies = [
        correct / total for correct, total in real_per_class.values() if total
    ]
    generated_correct = sum(
        generated_per_class[class_to_idx[label]][0] for label in selected_labels
    )
    generated_total = sum(
        generated_per_class[class_to_idx[label]][1] for label in selected_labels
    )
    metrics: dict[str, object] = {
        "real_validation_accuracy": real_correct / real_total if real_total else 0.0,
        "real_validation_balanced_accuracy": (
            sum(real_class_accuracies) / len(real_class_accuracies)
            if real_class_accuracies
            else 0.0
        ),
        "generated_label_accuracy": (
            generated_correct / generated_total if generated_total else 0.0
        ),
        "generated_samples": generated_total,
        "selected_labels": selected_labels,
        "classifier_epochs": classifier_epochs,
        "seed": seed,
    }
    with (destination / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, ensure_ascii=False, indent=2)

    with (destination / "per_class.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "class_id",
                "label",
                "real_validation_count",
                "real_validation_accuracy",
                "generated_count",
                "generated_label_accuracy",
            ],
        )
        writer.writeheader()
        for class_index, label in enumerate(generator_classes):
            real_correct_count, real_count = real_per_class[class_index]
            generated_correct_count, generated_count = generated_per_class.get(
                class_index, (0, 0)
            )
            writer.writerow(
                {
                    "class_id": class_index,
                    "label": label,
                    "real_validation_count": real_count,
                    "real_validation_accuracy": (
                        real_correct_count / real_count if real_count else ""
                    ),
                    "generated_count": generated_count,
                    "generated_label_accuracy": (
                        generated_correct_count / generated_count
                        if generated_count
                        else ""
                    ),
                }
            )

    torch.save(
        {
            "classifier_state_dict": classifier.cpu().state_dict(),
            "classes": generator_classes,
            "image_size": 64,
        },
        destination / "independent_classifier.pt",
    )
    print(f"Comparison grid: {destination / 'comparison.png'}")
    print(f"Metrics: {destination / 'metrics.json'}")
    print(
        "real_validation_accuracy={:.3f} "
        "real_validation_balanced_accuracy={:.3f} "
        "generated_label_accuracy={:.3f}".format(
            float(metrics["real_validation_accuracy"]),
            float(metrics["real_validation_balanced_accuracy"]),
            float(metrics["generated_label_accuracy"]),
        )
    )
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="outputs/evaluation")
    parser.add_argument(
        "--labels", nargs="+", help="Optional exact labels; defaults to all classes"
    )
    parser.add_argument("--samples-per-class", type=int, default=32)
    parser.add_argument("--real-examples", type=int, default=8)
    parser.add_argument("--classifier-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--min-samples-per-class", type=int, default=10)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        evaluate(
            args.manifest,
            args.checkpoint,
            args.output,
            labels=args.labels,
            samples_per_class=args.samples_per_class,
            real_examples=args.real_examples,
            classifier_epochs=args.classifier_epochs,
            batch_size=args.batch_size,
            workers=args.workers,
            min_samples_per_class=args.min_samples_per_class,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            device_name=args.device,
        )
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
