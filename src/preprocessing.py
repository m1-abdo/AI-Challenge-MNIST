"""Image preprocessing utilities for the drawing canvas."""

from __future__ import annotations

import numpy as np
from PIL import Image


def canvas_to_mnist(image_data: np.ndarray) -> np.ndarray:
    """Convert a white-on-black RGBA drawing into a normalized MNIST tensor.

    The returned shape is (1, 28, 28, 1), with floating-point values in [0, 1].
    """
    if image_data is None or image_data.size == 0:
        raise ValueError("لم يتم العثور على رسم لتحليله.")

    rgba = np.asarray(image_data)
    if rgba.ndim != 3 or rgba.shape[2] < 3:
        raise ValueError("صيغة الصورة غير مدعومة.")

    rgb = rgba[..., :3].astype(np.float32)
    if rgba.shape[2] >= 4:
        alpha = rgba[..., 3].astype(np.float32) / 255.0
        rgb *= alpha[..., None]

    # The canvas background is black, so the mean of RGB is sufficient here.
    grayscale = np.mean(rgb, axis=2).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(grayscale, mode="L")

    # Remove empty margins around the handwritten digit.
    mask = image.point(lambda pixel: 255 if pixel > 24 else 0)
    bbox = mask.getbbox()
    if bbox is None:
        raise ValueError("المساحة فارغة. ارسم رقماً باللون الأبيض أولاً.")

    digit = image.crop(bbox)
    width, height = digit.size
    side = max(width, height)

    # Keep proportions and place the digit inside a 20x20 area,
    # leaving a 4-pixel border similar to MNIST samples.
    digit.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), color=0)
    x = (28 - digit.width) // 2
    y = (28 - digit.height) // 2
    canvas.paste(digit, (x, y))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    return array.reshape(1, 28, 28, 1)
