"""Train the conditional glyph GAN."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from plate_glyph_gan.data import (
    GlyphDataset,
    filter_classes,
    read_manifest,
    split_by_plate,
)
from plate_glyph_gan.model import (
    ConditionalGlyphGenerator,
    ProjectionGlyphDiscriminator,
)


def _validate(
    loader: DataLoader,
    discriminator: ProjectionGlyphDiscriminator,
    device: torch.device,
) -> float:
    discriminator.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            _, class_logits = discriminator(images, labels)
            correct += int((class_logits.argmax(dim=1) == labels).sum().item())
            total += labels.numel()
    discriminator.train()
    return correct / total if total else 0.0


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    rows = read_manifest(args.manifest)
    rows, excluded_classes = filter_classes(
        rows,
        getattr(args, "min_samples_per_class", 10),
    )
    if excluded_classes:
        min_samples_per_class = getattr(args, "min_samples_per_class", 10)
        print(
            "Excluded classes with fewer than "
            f"{min_samples_per_class} samples: {', '.join(excluded_classes)}"
        )
    if not rows:
        raise ValueError("No samples remain after class filtering")
    train_rows, validation_rows = split_by_plate(
        rows, args.validation_fraction, args.seed
    )
    classes = sorted({row["label"] for row in rows})
    class_to_idx = {label: index for index, label in enumerate(classes)}
    train_data = GlyphDataset(train_rows, class_to_idx)
    validation_data = GlyphDataset(validation_rows, class_to_idx)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    generator = ConditionalGlyphGenerator(len(classes), args.latent_dim).to(device)
    discriminator = ProjectionGlyphDiscriminator(len(classes)).to(device)
    optimizer_g = torch.optim.Adam(
        generator.parameters(), lr=args.learning_rate, betas=(0.5, 0.999)
    )
    optimizer_d = torch.optim.Adam(
        discriminator.parameters(), lr=args.learning_rate, betas=(0.5, 0.999)
    )
    adversarial_loss = nn.BCEWithLogitsLoss()
    class_loss = nn.CrossEntropyLoss()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        generator.train()
        discriminator.train()
        loss_g_sum = loss_d_sum = batches = 0
        for real_images, labels in train_loader:
            real_images, labels = real_images.to(device), labels.to(device)
            batch_size = labels.size(0)
            real_targets = torch.ones(batch_size, device=device)
            fake_targets = torch.zeros(batch_size, device=device)

            optimizer_d.zero_grad(set_to_none=True)
            with torch.no_grad():
                fake_images = generator(
                    torch.randn(batch_size, args.latent_dim, device=device), labels
                )
            real_score, real_classes = discriminator(real_images, labels)
            fake_score, fake_classes = discriminator(fake_images, labels)
            loss_d = (
                adversarial_loss(real_score, real_targets)
                + adversarial_loss(fake_score, fake_targets)
                + class_loss(real_classes, labels)
                + 0.5 * class_loss(fake_classes, labels)
            )
            loss_d.backward()
            optimizer_d.step()

            optimizer_g.zero_grad(set_to_none=True)
            noise = torch.randn(batch_size, args.latent_dim, device=device)
            generated = generator(noise, labels)
            generated_score, generated_classes = discriminator(generated, labels)
            loss_g = adversarial_loss(generated_score, real_targets) + class_loss(
                generated_classes, labels
            )
            loss_g.backward()
            optimizer_g.step()

            loss_g_sum += float(loss_g.detach())
            loss_d_sum += float(loss_d.detach())
            batches += 1

        accuracy = _validate(validation_loader, discriminator, device)
        print(
            f"epoch={epoch}/{args.epochs} "
            f"loss_g={loss_g_sum / batches:.4f} loss_d={loss_d_sum / batches:.4f} "
            f"validation_class_accuracy={accuracy:.3f}"
        )

    torch.save(
        {
            "generator_state_dict": generator.state_dict(),
            "classes": classes,
            "latent_dim": args.latent_dim,
            "image_size": 64,
        },
        output,
    )
    print(f"Saved generator checkpoint to {output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, help="CSV with image,label,plate_id columns"
    )
    parser.add_argument("--output", default="checkpoints/plate_glyph_gan.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default=None, help="Defaults to CUDA when available, otherwise CPU"
    )
    parser.add_argument(
        "--min-samples-per-class",
        type=int,
        default=10,
        help="Exclude character classes with fewer labeled samples",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.latent_dim < 1
        or args.min_samples_per_class < 1
    ):
        raise SystemExit(
            "epochs, batch-size, latent-dim, and min-samples-per-class must be positive"
        )
    train(args)


if __name__ == "__main__":
    main()
