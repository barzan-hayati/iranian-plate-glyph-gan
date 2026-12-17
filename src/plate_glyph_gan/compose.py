"""Compose a visibly marked, non-official research sample from generated glyphs."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from plate_glyph_gan.generate import load_generator


def compose(
    checkpoint_path: str | Path,
    text: str,
    output_path: str | Path,
    seed: int = 42,
    device_name: str | None = None,
) -> Path:
    if not text:
        raise ValueError("text must contain at least one character")
    device = torch.device(
        device_name or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    generator, classes, latent_dim = load_generator(checkpoint_path, device)
    unknown = sorted(set(text) - set(classes))
    if unknown:
        raise ValueError(
            f"Characters missing from checkpoint vocabulary: {', '.join(unknown)}"
        )

    labels = torch.tensor(
        [classes.index(character) for character in text], device=device
    )
    noise_generator = torch.Generator(device=device).manual_seed(seed)
    # A shared style vector encourages glyphs in one sample to look more coherent.
    shared_style = torch.randn(1, latent_dim, generator=noise_generator, device=device)
    noise = shared_style.expand(len(text), -1).contiguous()
    with torch.no_grad():
        glyphs = generator(noise, labels).cpu().add(1).mul(127.5).clamp(0, 255).byte()

    glyph_width = 48
    glyph_height = 56
    margin = 12
    gap = 4
    band_height = 24
    canvas = Image.new(
        "RGB",
        (
            2 * margin + len(text) * glyph_width + (len(text) - 1) * gap,
            2 * margin + glyph_height + band_height,
        ),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw.rectangle(
        (1, 1, canvas.width - 2, canvas.height - 2), outline="#444444", width=2
    )
    for index, tensor in enumerate(glyphs):
        glyph = Image.fromarray(tensor.squeeze(0).numpy(), mode="L").resize(
            (glyph_width, glyph_height), Image.Resampling.LANCZOS
        )
        x = canvas.width - margin - glyph_width - index * (glyph_width + gap)
        canvas.paste(glyph.convert("RGB"), (x, margin))

    banner_y = canvas.height - band_height - 1
    draw.rectangle((2, banner_y, canvas.width - 2, canvas.height - 2), fill="#a50000")
    draw.text(
        (margin, banner_y + 5), "SYNTHETIC - RESEARCH - NOT A VALID PLATE", fill="white"
    )
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return destination


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--text",
        required=True,
        help="Unicode string whose characters are checkpoint labels",
    )
    parser.add_argument("--output", default="outputs/synthetic-research-sample.png")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        path = compose(args.checkpoint, args.text, args.output, args.seed, args.device)
    except (FileNotFoundError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
    print(f"Saved marked research image to {path}")


if __name__ == "__main__":
    main()
