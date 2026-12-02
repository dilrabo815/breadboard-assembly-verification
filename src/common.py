"""Shared constants and helpers."""
import re
from pathlib import Path

from PIL import Image, ImageOps

CLASSES = ["correct", "missing_wire", "missing_led", "missing_resistor", "incorrect_wire"]
GATES = ["and", "or"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".webp", ".bmp"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Folder names people actually type -> canonical class name
_LABEL_ALIASES = {
    "correct": "correct",
    "ok": "correct",
    "missing_wire": "missing_wire",
    "missingwire": "missing_wire",
    "missing_wirre": "missing_wire",
    "no_wire": "missing_wire",
    "missing_led": "missing_led",
    "missingled": "missing_led",
    "missng_led": "missing_led",
    "no_led": "missing_led",
    "missing_resistor": "missing_resistor",
    "missingresistor": "missing_resistor",
    "no_resistor": "missing_resistor",
    "incorrect_wire": "incorrect_wire",
    "incorrect_wire_placed": "incorrect_wire",
    "incorrect_wire_placement": "incorrect_wire",
    "misplaced_wire": "incorrect_wire",
    "wrong_wire": "incorrect_wire",
}


def normalize_label(name: str) -> str | None:
    key = re.sub(r"[\s\-]+", "_", name.strip().lower())
    return _LABEL_ALIASES.get(key)


def normalize_gate(name: str) -> str | None:
    # "and", "AND gate", "or_gate", "OR-photos" -> gate; but not "original" or "android"
    m = re.match(r"^(and|or)(?:$|[\s_\-]|gate)", name.strip().lower())
    return m.group(1) if m else None


def load_rgb(path: str | Path) -> Image.Image:
    """Open an image with phone EXIF rotation applied (phone photos are often stored sideways)."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")
