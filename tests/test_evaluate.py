import csv

import torch
from PIL import Image, ImageDraw

from plate_glyph_gan.evaluate import evaluate
from plate_glyph_gan.model import ConditionalGlyphGenerator


def test_evaluate_saves_grid_and_classifier_metrics(tmp_path) -> None:
    manifest_path = tmp_path / "characters.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image", "label", "plate_id"])
        writer.writeheader()
        for plate_index in range(4):
            for class_index, label in enumerate(("ب", "۲")):
                image_path = tmp_path / f"glyph_{plate_index}_{class_index}.png"
                image = Image.new("L", (32, 32), color=255)
                ImageDraw.Draw(image).line(
                    (5 + class_index * 10, 4, 5 + class_index * 10, 28), fill=0, width=4
                )
                image.save(image_path)
                writer.writerow(
                    {
                        "image": image_path.name,
                        "label": label,
                        "plate_id": f"plate_{plate_index}",
                    }
                )

    classes = ["ب", "۲"]
    generator = ConditionalGlyphGenerator(num_classes=len(classes), latent_dim=8)
    checkpoint_path = tmp_path / "generator.pt"
    torch.save(
        {
            "generator_state_dict": generator.state_dict(),
            "classes": classes,
            "latent_dim": 8,
            "image_size": 64,
        },
        checkpoint_path,
    )

    output_dir = tmp_path / "evaluation"
    metrics = evaluate(
        manifest_path,
        checkpoint_path,
        output_dir,
        samples_per_class=2,
        real_examples=1,
        classifier_epochs=1,
        batch_size=4,
        min_samples_per_class=1,
        validation_fraction=0.25,
        seed=7,
        device_name="cpu",
    )

    assert 0.0 <= metrics["real_validation_accuracy"] <= 1.0
    assert 0.0 <= metrics["generated_label_accuracy"] <= 1.0
    assert (output_dir / "comparison.png").is_file()
    assert (output_dir / "metrics.json").is_file()
    assert (output_dir / "per_class.csv").is_file()
    assert (output_dir / "independent_classifier.pt").is_file()
    with (output_dir / "per_class.csv").open(encoding="utf-8", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    assert len(list((output_dir / "generated" / "class_000").glob("*.png"))) == 2
