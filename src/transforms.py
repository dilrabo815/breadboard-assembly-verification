"""Image transforms.

Augmentations are chosen so they never change the true label:
  - no big crops (could cut off a wire end and turn "correct" into "missing_wire")
  - no grayscale / strong hue shifts (wire and LED colours carry information)
  - no random erasing (could hide the LED or resistor)
Flips and 180 degree rotations are fine: a mirrored AND/OR gate is still a valid (or
equally broken) circuit.
"""
import torch
from PIL import Image
from torchvision.transforms import v2 as T

from .common import IMAGENET_MEAN, IMAGENET_STD

PAD_FILL = (124, 116, 104)  # ImageNet mean colour


class Letterbox:
    """Resize the longest side to `size` and pad to a square, keeping the aspect ratio."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        scale = self.size / max(w, h)
        nw, nh = round(w * scale), round(h * scale)
        img = img.resize((nw, nh), Image.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), PAD_FILL)
        canvas.paste(img, ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


def geometric_and_photometric(size: int):
    """PIL -> PIL augmentation pipeline (used both on the fly and for offline copies)."""
    return T.Compose([
        Letterbox(size),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.5),
        T.RandomApply([T.RandomAffine(degrees=12, translate=(0.05, 0.05), scale=(0.9, 1.1),
                                      shear=5, fill=PAD_FILL)], p=0.8),
        T.RandomPerspective(distortion_scale=0.15, p=0.4, fill=PAD_FILL),
        T.ColorJitter(brightness=0.35, contrast=0.3, saturation=0.25, hue=0.02),
        T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.25),
        T.RandomAdjustSharpness(sharpness_factor=2, p=0.2),
    ])


def _to_tensor():
    return T.Compose([T.ToImage(), T.ToDtype(torch.float32, scale=True),
                      T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def train_transform(size: int):
    return T.Compose([geometric_and_photometric(size), _to_tensor(),
                      T.RandomApply([T.GaussianNoise(sigma=0.03)], p=0.2)])


def eval_transform(size: int):
    return T.Compose([Letterbox(size), _to_tensor()])
