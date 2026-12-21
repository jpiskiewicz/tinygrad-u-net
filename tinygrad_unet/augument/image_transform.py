import math
from typing import override, final
from abc import ABC, abstractmethod
from PIL import Image
from tinygrad_unet.augument.common import SIZE, Transform


type ImagePair = tuple[Image.Image, Image.Image]


class ImageTransform(Transform[Image.Image], ABC):
  @override
  @abstractmethod
  def apply(self, image: Image.Image, mask: Image.Image) -> ImagePair: pass
  
  
@final
class Rotate(ImageTransform):
  def apply_one(self, image: Image.Image) -> Image.Image:
    angle = self.strength * 45
    # Original dimensions
    w, h = image.size

    # Convert angle to radians for math functions
    angle_rad = math.radians(angle)

    # Compute the expanded bounding box size after rotation (for the canvas)
    cos_a = abs(math.cos(angle_rad))
    sin_a = abs(math.sin(angle_rad))
    new_w = int(math.ceil(w * cos_a + h * sin_a))
    new_h = int(math.ceil(w * sin_a + h * cos_a))

    # Perform the rotation with expansion (transparent fill for corners)
    rotated = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=True)

    width_is_longer = w >= h
    side_long, side_short = (w, h) if width_is_longer else (h, w)

    sin_a_val, cos_a_val = abs(math.sin(angle_rad)), abs(math.cos(angle_rad))

    if side_short <= 2.0 * sin_a_val * cos_a_val * side_long or abs(sin_a_val - cos_a_val) < 1e-10:
        # Half-constrained: two crop corners touch the longer side
        x = 0.5 * side_short
        wr, hr = (x / sin_a_val, x / cos_a_val) if width_is_longer else (x / cos_a_val, x / sin_a_val)
    else:
        # Fully-constrained: crop touches all 4 sides
        cos_2a = cos_a_val * cos_a_val - sin_a_val * sin_a_val
        wr = (w * cos_a_val - h * sin_a_val) / cos_2a
        hr = (h * cos_a_val - w * sin_a_val) / cos_2a

    # Ensure positive dimensions and round to int
    wr = max(0, int(math.floor(wr)))
    hr = max(0, int(math.floor(hr)))

    # Crop from the center of the rotated image
    left = (new_w - wr) // 2
    top = (new_h - hr) // 2
    right = left + wr
    bottom = top + hr

    cropped = rotated.crop((left, top, right, bottom))

    return cropped

  @override
  def apply(self, image: Image.Image, mask: Image.Image) -> ImagePair:
    return self.apply_one(image), self.apply_one(mask)


@final
class Zoom(ImageTransform):
  def __init__(self, strength: float):
    super().__init__(strength)
    crop = SIZE * self.strength * 0.25
    self.border = crop // 2

  def apply_one(self, image: Image.Image) -> Image.Image:
    return image.crop((self.border, self.border, SIZE - self.border, SIZE - self.border))

  @override
  def apply(self, image: Image.Image, mask: Image.Image) -> ImagePair: return self.apply_one(image), self.apply_one(mask)


@final
class Translate(ImageTransform):
  def __init__(self, strength: float):
    super().__init__(strength)

    max_shift = SIZE * 0.25     # 25% of side length

    # Angle: 0° = right, 90° = down, 180° = left, 270° = up
    angle_deg = self.strength * 360
    angle_rad = math.radians(angle_deg)

    # Displacement vector (positive = content moves in that direction)
    dx = math.cos(angle_rad) * max_shift   # x: positive = right
    dy = math.sin(angle_rad) * max_shift   # y: positive = down

    # Crop amounts (we crop opposite to movement direction)
    left   = max(0,  dx)     # crop left   when moving content right
    right  = max(0, -dx)     # crop right  when moving content left
    top    = max(0,  dy)     # crop top    when moving content down
    bottom = max(0, -dy)     # crop bottom when moving content up

    # Create crop box (all values are safe since max_shift = 0.25×size)
    self.crop_box = (
        int(left),           # left
        int(top),            # top
        int(SIZE - right),   # right
        int(SIZE - bottom)   # bottom
    )


  @override
  def apply(self, image: Image.Image, mask: Image.Image) -> ImagePair:
    return image.crop(self.crop_box), mask.crop(self.crop_box)
