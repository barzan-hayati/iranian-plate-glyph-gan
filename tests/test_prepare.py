import csv
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

from plate_glyph_gan.prepare import prepare


def test_prepare_creates_grayscale_crops_and_manifest(tmp_path) -> None:
    source_dir = tmp_path / "plates"
    source_dir.mkdir()
    Image.new("RGB", (100, 50), color=(255, 255, 255)).save(source_dir / "00001.jpg")

    root = ET.Element("annotation")
    obj = ET.SubElement(root, "object")
    ET.SubElement(obj, "name").text = "ب"
    box = ET.SubElement(obj, "bndbox")
    ET.SubElement(box, "xmin").text = "10"
    ET.SubElement(box, "ymin").text = "5"
    ET.SubElement(box, "xmax").text = "30"
    ET.SubElement(box, "ymax").text = "45"
    ET.ElementTree(root).write(source_dir / "00001.xml", encoding="utf-8", xml_declaration=True)

    output_dir = tmp_path / "prepared"
    manifest, counts, stats = prepare([source_dir], output_dir)

    assert stats["xml_files"] == 1
    assert stats["crops"] == 1
    assert counts["ب"] == 1
    with manifest.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["label"] == "ب"
    assert rows[0]["plate_id"].endswith(":00001")
    relative_crop_path = Path(rows[0]["image"])
    assert not relative_crop_path.is_absolute()
    crop_path = output_dir / relative_crop_path
    with Image.open(crop_path) as crop:
        assert crop.mode == "L"
