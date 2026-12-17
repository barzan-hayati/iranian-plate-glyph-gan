import argparse
import csv

from PIL import Image, ImageDraw

from plate_glyph_gan.compose import compose
from plate_glyph_gan.generate import generate
from plate_glyph_gan.train import train


def test_train_generate_and_compose_pipeline(tmp_path) -> None:
    manifest_path = tmp_path / "characters.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "label", "plate_id"])
        writer.writeheader()
        for plate_index in range(4):
            for char_index, label in enumerate(("ب", "۲")):
                image_path = tmp_path / f"glyph_{plate_index}_{char_index}.png"
                image = Image.new("L", (32, 32), color=255)
                ImageDraw.Draw(image).line((8 + char_index, 5, 15, 27), fill=0, width=3)
                image.save(image_path)
                writer.writerow(
                    {
                        "image": image_path.name,
                        "label": label,
                        "plate_id": f"plate_{plate_index}",
                    }
                )

    checkpoint_path = tmp_path / "generator.pt"
    train(
        argparse.Namespace(
            manifest=str(manifest_path),
            output=str(checkpoint_path),
            epochs=1,
            batch_size=4,
            latent_dim=8,
            learning_rate=0.0002,
            validation_fraction=0.25,
            workers=0,
            seed=7,
            device="cpu",
            min_samples_per_class=1,
        )
    )

    generated_paths = generate(checkpoint_path, "ب", 2, tmp_path / "glyphs", seed=9, device_name="cpu")
    composed_path = compose(checkpoint_path, "۲ب۲", tmp_path / "sample.png", seed=9, device_name="cpu")

    assert len(generated_paths) == 2
    assert all(path.is_file() for path in generated_paths)
    assert composed_path.is_file()
    with Image.open(composed_path) as image:
        assert image.mode == "RGB"
        assert image.getpixel((4, image.height - 4)) == (165, 0, 0)
