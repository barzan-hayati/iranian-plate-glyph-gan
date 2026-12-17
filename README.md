# Iranian Plate Glyph GAN

A research-oriented, class-conditional GAN for learning the appearance of
individual Iranian plate digits and letters from labeled character crops. The
generator accepts a character label and a random style vector; reuse the same
style vector across glyphs when you want a visually consistent sample.

It does not infer a valid plate-number vocabulary. Composed images are clearly
marked `SYNTHETIC - RESEARCH` and are intended only for OCR/data-augmentation
experiments, not as real or valid vehicle plates.

## 1. Install

Python 3.10+ is required. Install a PyTorch build suitable for your CPU/CUDA
setup, then install this project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## 2. Prepare labeled character crops

If you have Pascal-VOC XML annotations beside the JPEG plate crops, extract
them directly:

```bash
plate-glyph-prepare \
  --source-dir /path/to/plate_dataset/validation \
  --output data/prepared-real
```

Replace the example path with your dataset directory. Keep distinct dataset
sources separate unless you intentionally combine them. The generated crops,
manifests, checkpoints, and evaluation output are local artifacts and are
excluded from Git by `.gitignore`.

Create a CSV manifest with these columns:

```csv
image,label,plate_id
characters/001.png,ب,plate_0001
characters/002.png,۲,plate_0001
characters/003.png,م,plate_0002
```

`image` may be absolute or relative to the CSV file. `label` is the exact
character class, and `plate_id` identifies the source physical plate. Keep
characters from the same source plate together: the trainer makes a
plate-grouped validation split to avoid leakage. Check class counts and
correct labels before training; every class must occur in the training split.

For plates that have only text labels, first crop and label the characters.
Do not split individual crops randomly because neighboring glyphs from the
same plate share the same print and capture conditions.

## 3. Train

```bash
plate-glyph-train \
  --manifest data/characters.csv \
  --output checkpoints/plate_glyph_gan.pt \
  --epochs 100 \
  --batch-size 64
```

For a quick CPU smoke test, use `--epochs 1 --batch-size 8`. The checkpoint
stores the ordered class vocabulary and model dimensions for inference.
Training uses a class-conditional generator, a projection discriminator with
an auxiliary character-classification head, and plate-ID-disjoint train and
validation sets. Validation reports discriminator character accuracy as a
diagnostic, not as proof that generated glyphs are correct.

## 4. Generate glyphs

```bash
plate-glyph-generate \
  --checkpoint checkpoints/plate_glyph_gan.pt \
  --label ب \
  --count 16 \
  --output outputs/glyphs
```

The same noise vector can be passed to multiple characters through the Python
API to encourage shared style:

```python
import torch
from plate_glyph_gan.model import ConditionalGlyphGenerator

# See src/plate_glyph_gan/generate.py for checkpoint loading and class lookup.
# Reuse one z tensor and pass different class IDs to the generator.
```

## 5. Compose a marked research sample

Pass one Unicode character per glyph in the text (and ensure every character
exists in the checkpoint vocabulary):

```bash
plate-glyph-compose \
  --checkpoint checkpoints/plate_glyph_gan.pt \
  --text "۱۲ب۳۴۵" \
  --output outputs/sample.png
```

This produces a simple, non-official layout with a prominent synthetic-data
label. It is not a replica of an issued plate format.

## 6. Evaluate generated glyphs

Train an independent classifier on the real training portion of the manifest,
using the same deterministic plate-grouped split, then compare generated crops
against held-out real crops:

```bash
plate-glyph-evaluate \
  --manifest data/prepared-real/characters.csv \
  --checkpoint checkpoints/real-glyph-gan.pt \
  --output outputs/real-glyph-evaluation \
  --classifier-epochs 10 \
  --samples-per-class 32
```

By default, the evaluator checks every class in the GAN checkpoint. Use
`--labels 0 1 ب` to inspect selected classes. It writes:

- `comparison.png`: held-out real examples and generated examples side by side.
- `generated/class_*/`: individual generated glyph PNGs.
- `metrics.json` and `per_class.csv`: real validation accuracy and generated
  label accuracy, both overall and per class.
- `independent_classifier.pt`: the separately trained classifier.

Generated label accuracy is the fraction of generated glyphs classified as
their requested labels. Check real validation accuracy too: a weak verifier
cannot provide a meaningful generator score. These are isolated-character
classification metrics, not full-plate OCR accuracy or proof of improved
real-world ALPR performance.

## Dataset and model notes

- Input crops are converted to grayscale, resized to 64x64, and normalized to
  `[-1, 1]`.
- The basic DCGAN-like architecture is intentionally a first baseline. On a
  small dataset, compare it against direct font rendering plus image
  augmentation before investing in StyleGAN2-ADA.
- Inspect generated samples and evaluate with an independent OCR model on a
  held-out real dataset. GAN discriminator accuracy and image similarity
  metrics alone do not establish OCR utility.
- Use only images you are permitted to process, and do not use generated
  outputs to impersonate real issued plates.
