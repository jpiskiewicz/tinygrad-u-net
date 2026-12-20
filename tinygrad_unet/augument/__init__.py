from dataclasses import dataclass, field
from pathlib import Path
from multiprocessing import Queue, shared_memory
from concurrent.futures import Future
from tinygrad.tensor import Tensor
from tinygrad_unet.augument.image_transform import Rotate, Zoom, Translate
from tinygrad_unet.augument.tensor_transform import TensorTransform, SmoothDeform
from tinygrad_unet.dataset import load_dataset
from PIL import Image


@dataclass
class TransformTicket:
  epoch: int
  index: int
  
  
@dataclass
class ImageTransformResult(TransformTicket):
  image: Image.Image
  label: Image.Image
  

@dataclass
class TensorTransformResult(TransformTicket):
  image: Tensor
  label: Tensor


@dataclass
class EpochState:
  epoch: int
  results: shared_memory.SharedMemory
  total: int
  done: int = 0
  image_futures: set[Future[ImageTransformResult]] = field(default_factory=set)


@dataclass(frozen=True)
class LoadDataset: 
  path: Path
  

@dataclass(frozen=True)
class ExecuteTransform:
  transform: TensorTransform
  tensor_index: int
  

@dataclass(frozen=True)
class CompileResults:
  images: list[Image.Image]
  labels: list[Image.Image]
  out_path: Path
  
 
class ShutDown: pass 
  

Command = LoadDataset | ExecuteTransform | CompileResults | ShutDown


def execute_load(path: Path, images_shm: shared_memory.SharedMemory) -> tuple[Tensor, Tensor]:
  images, labels = load_dataset(str(path)) # TODO)) Make load_dataset take in Path if sensible


def tinygrad_process(command_q: Queue[Command], images_shm: shared_memory.SharedMemory):
  images: Tensor | None = None
  labels: Tensor | None = None
  
  while True:
    command = command_q.get()
    match command:
      case LoadDataset(path=path):
        images, labels = execute_load(path, images_shm)
      case ExecuteTransform(transform=transform, tensor_index=tensor_index):
        pass
      case CompileResults(images=images_out, labels=labels_out):
        pass
      

class AugumentPipeline:
  WORKERS = 4
  MAX_INFLIGHT_EPOCHS = 2
  CPU_TRANSFORMS = [Rotate, Zoom, Translate]
  GPU_TRANSFORMS = [SmoothDeform]
  
  def __init__(self, ):
    command_q= Queue()