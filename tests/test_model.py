import torch

from plate_glyph_gan.model import (
    ConditionalGlyphGenerator,
    ProjectionGlyphDiscriminator,
)


def test_generator_and_discriminator_shapes() -> None:
    generator = ConditionalGlyphGenerator(num_classes=4, latent_dim=16)
    discriminator = ProjectionGlyphDiscriminator(num_classes=4)
    labels = torch.tensor([0, 2])

    images = generator(torch.randn(2, 16), labels)
    scores, class_logits = discriminator(images, labels)

    assert images.shape == (2, 1, 64, 64)
    assert scores.shape == (2,)
    assert class_logits.shape == (2, 4)
