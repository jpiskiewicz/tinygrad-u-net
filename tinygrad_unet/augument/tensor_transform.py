from typing import override
from abc import ABC, abstractmethod
from tinygrad.tensor import Tensor
from tinygrad_unet.augument.common import Transform


type TensorPair = tuple[Tensor, Tensor]


class TensorTransform(Transform[Tensor], ABC):
  @override
  @abstractmethod
  def apply(self, image: Tensor, mask: Tensor) -> TensorPair: pass