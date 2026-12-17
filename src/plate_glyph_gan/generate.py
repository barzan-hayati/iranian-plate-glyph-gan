"""Generate labeled glyph images from a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from plate_glyph_gan.model import ConditionalGlyphGenerator


def load_generator(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[ConditionalGlyphGenerator, list[str], int]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    classes = checkpoint["classes"]
    latent_dim = int(checkpoint["latent_dim"])
    generator = ConditionalGlyphGenerator(len(classes), latent_dim)
    generator.load_state_dict(checkpoint["generator_state_dict"])
    generator.to(device).eval()
    return generator, classes, latent_dim


def generate(
    checkpoint_path: str | Path,
    label: str,
    count: int,
    output_dir: str | Path,
    seed: int = 42,
    device_name: str | None = None,
) -> list[Path]:
    if count < 1:
        raise ValueError("count must be positive")
    device = torch.device(
        device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    generator, classes, latent_dim = load_generator(checkpoint_path, device)
    if label not in classes:
        raise ValueError(
            f"Unknown label {label!r}; checkpoint classes: {', '.join(classes)}"
        )

    rng = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(count, latent_dim, generator=rng, device=device)
    labels = torch.full((count,), classes.index(label), dtype=torch.long, device=device)
    with torch.no_grad():
        generated = (
            generator(noise, labels).cpu().add(1).mul(127.5).clamp(0, 255).byte()
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for index, tensor in enumerate(generated):
        path = destination / f"{index:04d}.png"
        Image.fromarray(tensor.squeeze(0).numpy(), mode="L").save(path)
        paths.append(path)
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--label", required=True, help="Exact class label from the training manifest"
    )
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--output", default="outputs/glyphs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        paths = generate(
            args.checkpoint, args.label, args.count, args.output, args.seed, args.device
        )
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
    print(f"Saved {len(paths)} glyphs to {args.output}")


if __name__ == "__main__":
    main()
