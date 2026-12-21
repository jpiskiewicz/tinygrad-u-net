from abc import ABC, abstractmethod


SIZE = 240


class Transform[T](ABC):
  def __init__(self, strength: float):
    self.strength: float = strength

  @abstractmethod
  def apply(self, image: T, mask: T) -> tuple[T, T]: pass

