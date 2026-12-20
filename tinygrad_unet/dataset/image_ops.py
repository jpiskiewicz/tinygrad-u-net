#!/usr/bin/env python3

"""CPU-only image transforms for TrivialAugument workers (no tinygrad imports)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import final, override, NamedTuple

import numpy as np
from PIL import Image

SIZE = 240


class ImageTransform(ABC):
  def __init__(self, strength: float):
    self.strength: float = strength

  @abstractmethod
  def apply(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]: pass


@final
class Rotate(ImageTransform):
  def apply_one(self, image: Image.Image) -> Image.Image:
    angle = self.strength * 45
    w, h = image.size
    angle_rad = math.radians(angle)
    cos_a = abs(math.cos(angle_rad))
    sin_a = abs(math.sin(angle_rad))
    new_w = int(math.ceil(w * cos_a + h * sin_a))
    new_h = int(math.ceil(w * sin_a + h * cos_a))
    rotated = image.rotate(angle, resample=Image.BICUBIC, expand=True)
    width_is_longer = w >= h
    side_long, side_short = (w, h) if width_is_longer else (h, w)
    sin_a_val, cos_a_val = abs(math.sin(angle_rad)), abs(math.cos(angle_rad))
    if side_short <= 2.0 * sin_a_val * cos_a_val * side_long or abs(sin_a_val - cos_a_val) < 1e-10:
      x = 0.5 * side_short
      wr, hr = (x / sin_a_val, x / cos_a_val) if width_is_longer else (x / cos_a_val, x / sin_a_val)
    else:
      cos_2a = cos_a_val * cos_a_val - sin_a_val * sin_a_val
      wr = (w * cos_a_val - h * sin_a_val) / cos_2a
      hr = (h * cos_a_val - w * sin_a_val) / cos_2a
    wr = max(0, int(math.floor(wr)))
    hr = max(0, int(math.floor(hr)))
    left = (new_w - wr) // 2
    top = (new_h - hr) // 2
    right = left + wr
    bottom = top + hr
    return rotated.crop((left, top, right, bottom))

  @override
  def apply(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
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
  def apply(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
    return self.apply_one(image), self.apply_one(mask)


@final
class Translate(ImageTransform):
  def __init__(self, strength: float):
    super().__init__(strength)
    size = SIZE
    max_shift = size * 0.25
    angle_deg = self.strength * 360
    angle_rad = math.radians(angle_deg)
    dx = math.cos(angle_rad) * max_shift
    dy = math.sin(angle_rad) * max_shift
    left = max(0, dx)
    right = max(0, -dx)
    top = max(0, dy)
    bottom = max(0, -dy)
    self.crop_box = (int(left), int(top), int(size - right), int(size - bottom))

  @override
  def apply(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
    return image.crop(self.crop_box), mask.crop(self.crop_box)


IMAGE_TRANSFORMATIONS: dict[str, type[ImageTransform]] = {cls.__name__: cls for cls in (Rotate, Zoom, Translate)}


def apply_image_transform_to_float16(transform_name: str, strength: float, image_u8: np.ndarray, mask_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Apply a named ImageTransform and return float16 HxW arrays in [0, 1]."""
  transform = IMAGE_TRANSFORMATIONS[transform_name](strength)
  out_img, out_mask = transform.apply(Image.fromarray(image_u8), Image.fromarray(mask_u8))
  out_img = out_img.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
  out_mask = out_mask.resize((SIZE, SIZE), Image.Resampling.NEAREST)
  scale = np.float16(1) / np.float16(255)
  img_f = np.asarray(out_img, dtype=np.float16) * scale
  mask_f = np.asarray(out_mask, dtype=np.float16) * scale
  return img_f, mask_f


_BASE_IMAGES: np.ndarray | None = None
_BASE_LABELS: np.ndarray | None = None
_BASE_SHM_NAMES: tuple[str, str] | None = None


def init_image_worker(images_shm_name: str, labels_shm_name: str, count: int) -> None:
  """Pool initializer: attach read-only views of the base dataset shared memory."""
  global _BASE_IMAGES, _BASE_LABELS, _BASE_SHM_NAMES
  from multiprocessing import shared_memory
  img_shm = shared_memory.SharedMemory(name=images_shm_name)
  lbl_shm = shared_memory.SharedMemory(name=labels_shm_name)
  _BASE_IMAGES = np.ndarray((count, SIZE, SIZE), dtype=np.uint8, buffer=img_shm.buf)
  _BASE_LABELS = np.ndarray((count, SIZE, SIZE), dtype=np.uint8, buffer=lbl_shm.buf)
  _BASE_SHM_NAMES = (images_shm_name, labels_shm_name)


class ImageWorkerJobResult(NamedTuple):
  epoch: int
  sample: int
  error: str | None


def image_worker_job(job: tuple[int, int, str, float, str, int]) -> ImageWorkerJobResult:
  """Apply one image transform into the epoch result shared memory. Returns (epoch, sample, error)."""
  from multiprocessing import shared_memory
  epoch, sample, transform_name, strength, result_shm_name, count = job
  assert _BASE_IMAGES is not None and _BASE_LABELS is not None
  try:
    out_img, out_mask = apply_image_transform_to_float16(transform_name, strength, _BASE_IMAGES[sample], _BASE_LABELS[sample])
    result_shm = shared_memory.SharedMemory(name=result_shm_name)
    plane_bytes = count * SIZE * SIZE * 2
    images = np.ndarray((count, SIZE, SIZE), dtype=np.float16, buffer=result_shm.buf, offset=0)
    labels = np.ndarray((count, SIZE, SIZE), dtype=np.float16, buffer=result_shm.buf, offset=plane_bytes)
    images[sample] = out_img
    labels[sample] = out_mask
    result_shm.close()
    return ImageWorkerJobResult(epoch, sample, None)
  except Exception as exc:
    return ImageWorkerJobResult(epoch, sample, f"{type(exc).__name__}: {exc}")
