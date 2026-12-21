from typing import override, final, cast
from abc import ABC, abstractmethod
import numpy as np
from tinygrad.dtype import dtypes
from tinygrad.tensor import Tensor
from tinygrad.engine.jit import TinyJit
from tinygrad_unet.augument.common import Transform


type TensorPair = tuple[Tensor, Tensor]


class TensorTransform(Transform[Tensor], ABC):
  @override
  @abstractmethod
  def apply(self, image: Tensor, mask: Tensor) -> TensorPair: pass
  

@final
class SmoothDeform(TensorTransform):
  def __init__(self, strength: float):
    super().__init__(strength)
    KERNEL_SIZE = 3
    self.kernel = Tensor(np.random.normal(loc=0, scale=10 * strength, size=(KERNEL_SIZE, KERNEL_SIZE, 2)).astype(np.float16), device=Device.DEFAULT).realize()

  def source_coords(self, in_size: int, out_size: int) -> Tensor:
      """
      This is a sampling map which pairs the output pixels to source pixels.
      The values can be fractional which means that a given position in the output
      tensor maps to some place in between two pixels in the source tensor.
      """
      return Tensor.arange(out_size, dtype=dtypes.float16).add(0.5).div(out_size/in_size).sub(0.5)

  def cubic_close(self, x: Tensor, a: float) -> Tensor: return ((a + 2) * x - (a + 3)) * x**2 + 1

  def cubic_far(self, x: Tensor, a: float) -> Tensor: return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a

  def cubic_weights(self, t: Tensor, a: float = -0.5) -> tuple[Tensor, ...]:
      return self.cubic_far(t + 1, a), self.cubic_close(t, a), self.cubic_close(1 - t, a), self.cubic_far(2 - t, a)

  def bicubic_conv(self, x: Tensor, i: int, base: Tensor, t: Tensor, weight_dims: tuple[sint, ...], index_dims: tuple[sint, ...]) -> Tensor:
      """
      This performs bicubic convolution in a single dimension.
      """
      weights = self.cubic_weights(t)
      out = Tensor.zeros(index_dims, dtype=dtypes.float16)
      for offset, weight in zip((-1, 0, 1, 2), weights):
          idx = (base + offset).clip(0, x.shape[i] - 1).reshape(weight_dims).expand(index_dims)
          samples = x.gather(i, idx)
          out += samples * weight.reshape(weight_dims).expand(index_dims)
      return out

  def kernel_upscale(self, kernel: Tensor) -> Tensor:
    """
    Perform bicubic interpolation on the kernel in order to bring it up to the provided dimensions.
    """
    x = kernel
    for i in range(2): # Bicubic convolution is a separable operation
        src = self.source_coords(int(kernel.shape[i]), SIZE)
        base = src.floor().cast(dtypes.int)
        t = src - base
        weight_dims = SIZE if i == 0 else 1, SIZE if i == 1 else 1, 1
        index_dims = SIZE, SIZE if i == 1 else kernel.shape[1], 2
        x = self.bicubic_conv(x, i, base, t, weight_dims, index_dims)
    return x

  def construct_sampling_maps(self, kernel: Tensor) -> TensorPair:
    shift_map = self.kernel_upscale(kernel)
    shift_map_x = shift_map[:, :, 0]
    shift_map_y = shift_map[:, :, 1]
    xs = Tensor.arange(SIZE).reshape(1, SIZE).expand(SIZE, SIZE).add(shift_map_x).clip(0, SIZE - 1)
    ys = Tensor.arange(SIZE).reshape(SIZE, 1).expand(SIZE, SIZE).add(shift_map_y).clip(0, SIZE - 1)
    return xs, ys

  def remap_nb(self, image: Tensor, xs: Tensor, ys: Tensor) -> Tensor:
      """
      This remaps the image pixels using nearest-neighbour using the x and y coordinate maps.
      It rounds fractional values so that one source pixel can map to multiple
      output pixels. The opposite is also true - some source pixels can map to
      nothing so they get lost.
      """
      return image[ys.round().cast(dtypes.int), xs.round().cast(dtypes.int)].reshape(1, 1, *image.shape)

  def remap_bicubic(self, image: Tensor, xs: Tensor, ys: Tensor) -> Tensor:
      """
      This takes in the image and two x and y coordinate maps.
      The maps can contain fractional values. Fractions are treated as weights
      for the bicubic interpolation. They define which of the 4 neighbouring pixels
      contribute the most to the value of the current output pixel.
      """
      x0 = xs.floor().cast(dtypes.int)
      y0 = ys.floor().cast(dtypes.int)
      tx = xs - x0
      ty = ys - y0
      wxs = self.cubic_weights(tx)
      wys = self.cubic_weights(ty)

      def sample(ox: int, oy: int) -> Tensor: return image[(y0 + oy).clip(0, image.shape[0] - 1), (x0 + ox).clip(0, image.shape[1] - 1)]

      row0 = sample(-1, -1) * wxs[0] + sample(0, -1) * wxs[1] + sample(1, -1) * wxs[2] + sample(2, -1) * wxs[3]
      row1 = sample(-1, 0) * wxs[0] + sample(0, 0) * wxs[1] + sample(1, 0) * wxs[2] + sample(2, 0) * wxs[3]
      row2 = sample(-1, 1) * wxs[0] + sample(0, 1) * wxs[1] + sample(1, 1) * wxs[2] + sample(2, 1) * wxs[3]
      row3 = sample(-1, 2) * wxs[0] + sample(0, 2) * wxs[1] + sample(1, 2) * wxs[2] + sample(2, 2) * wxs[3]

      return (row0 * wys[0] + row1 * wys[1] + row2 * wys[2] + row3 * wys[3]).clamp(0, 1).reshape(1, 1, *image.shape)

  @TinyJit
  def smooth_deform(self, kernel: Tensor, image: Tensor, mask: Tensor) -> TensorPair:
    xs, ys = self.construct_sampling_maps(kernel)
    return self.remap_bicubic(image, xs, ys), self.remap_nb(mask, xs, ys)

  @override
  def apply(self, image: Tensor, mask: Tensor) -> TensorPair:
     # tinygrad wraps jitted functions into a getter method which doesn't have any typing set up.
     # That's why we need to explicitly cast the return value of smooth_deform.
     # https://github.com/tinygrad/tinygrad/blob/master/tinygrad/engine/jit.py?utm_source=chatgpt.com#L120
    return cast(TensorPair, self.smooth_deform(self.kernel, image, mask))