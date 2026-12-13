#!/usr/bin/env python3

"""CPU image-pool + sequential GPU tensor pipeline for TrivialAugument epochs."""

from __future__ import annotations

import os
import tempfile
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from multiprocessing import get_context, shared_memory
from random import choice, random
from typing import Callable

import numpy as np
from tinygrad.nn.state import safe_save
from tinygrad.tensor import Tensor

from tinygrad_unet.dataset.image_ops import SIZE, ImageTransform, image_worker_job, init_image_worker


@dataclass
class _EpochState:
  epoch: int
  result_shm: shared_memory.SharedMemory
  pending: int
  done: int = 0
  image_futures: set[Future] = field(default_factory=set)
  tensor_jobs: list[tuple[int, str, float]] = field(default_factory=list)


def augumented_dataset_path(dataset_location: str, epoch: int) -> str:
  """Path used by the augument script / train pickup for a given epoch."""
  return f"{dataset_location.split('.')[0]}_{epoch}.safetensors"


def default_workers() -> int:
  return os.cpu_count() or 1


def _result_views(shm: shared_memory.SharedMemory, count: int) -> tuple[np.ndarray, np.ndarray]:
  plane_bytes = count * SIZE * SIZE * 2
  images = np.ndarray((count, SIZE, SIZE), dtype=np.float16, buffer=shm.buf, offset=0)
  labels = np.ndarray((count, SIZE, SIZE), dtype=np.float16, buffer=shm.buf, offset=plane_bytes)
  return images, labels


def _write_tensor_result(shm: shared_memory.SharedMemory, count: int, sample: int, image: Tensor, mask: Tensor) -> None:
  images, labels = _result_views(shm, count)
  images[sample] = image.reshape(SIZE, SIZE).numpy().astype(np.float16)
  labels[sample] = mask.reshape(SIZE, SIZE).numpy().astype(np.float16)


def _assemble_and_save(shm: shared_memory.SharedMemory, count: int, dataset_location: str, epoch: int) -> None:
  images_np, labels_np = _result_views(shm, count)
  images = Tensor(images_np.reshape(count, 1, 1, SIZE, SIZE).copy())
  labels = Tensor(labels_np.reshape(count, 1, 1, SIZE, SIZE).copy())
  path = augumented_dataset_path(dataset_location, epoch)
  out_dir = os.path.dirname(path) or "."
  os.makedirs(out_dir, exist_ok=True)
  fd, tmp_path = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".tmp", dir=out_dir)
  os.close(fd)
  try:
    safe_save({"images": images, "labels": labels}, tmp_path)
    os.replace(tmp_path, path)
  except Exception:
    if os.path.exists(tmp_path): os.unlink(tmp_path)
    raise


def _close_unlink(shm: shared_memory.SharedMemory | None) -> None:
  if shm is None: return
  try: shm.close()
  except Exception: pass
  try: shm.unlink()
  except Exception: pass


def run_augument_pipeline(
  dataset_location: str,
  start_epoch: int,
  epochs: int,
  max_transform_strength: float = 1.0,
  transformations: list | None = None,
  workers: int | None = None,
  max_inflight_epochs: int = 2,
  transform_strength: Callable[[], float] | None = None,
) -> None:
  """
  Generate augmented epoch datasets with a CPU image process pool and sequential
  GPU tensor transforms in this process. Output paths match augumented_dataset_path.
  """
  from tinygrad_unet.dataset import TRANSFORMATIONS, TensorTransform, TrivialAugument, load_dataset

  if workers is None: workers = default_workers()
  if workers < 1: raise ValueError("workers must be >= 1")
  if max_inflight_epochs < 1: raise ValueError("max_inflight_epochs must be >= 1")
  if transform_strength is None: transform_strength = lambda: random() * max_transform_strength

  transform_classes = list(TRANSFORMATIONS.values()) if transformations is None else list(transformations)
  if len(transform_classes) == 0: raise ValueError("at least one transformation must be enabled")

  print(f"Loading base dataset from {dataset_location}...", flush=True)
  dataset = load_dataset(dataset_location)
  aug = TrivialAugument(dataset, transform_strength, transformations=transform_classes)
  count = len(aug.images)
  images_u8 = np.stack([np.asarray(im, dtype=np.uint8) for im in aug.images])
  labels_u8 = np.stack([np.asarray(im, dtype=np.uint8) for im in aug.labels])

  base_img_shm = shared_memory.SharedMemory(create=True, size=images_u8.nbytes)
  base_lbl_shm = shared_memory.SharedMemory(create=True, size=labels_u8.nbytes)
  np.ndarray(images_u8.shape, dtype=np.uint8, buffer=base_img_shm.buf)[:] = images_u8
  np.ndarray(labels_u8.shape, dtype=np.uint8, buffer=base_lbl_shm.buf)[:] = labels_u8

  epoch_ids = list(range(start_epoch, epochs + 1))
  next_epoch_idx = 0
  inflight: dict[int, _EpochState] = {}
  pool: ProcessPoolExecutor | None = None
  ctx = get_context("spawn")
  result_shm_size = 2 * count * SIZE * SIZE * 2

  def admit(epoch: int) -> _EpochState:
    result_shm = shared_memory.SharedMemory(create=True, size=result_shm_size)
    state = _EpochState(epoch=epoch, result_shm=result_shm, pending=count)
    print(f"Generating dataset for epoch {epoch}...", flush=True)
    for sample in range(count):
      cls = choice(transform_classes)
      strength = transform_strength()
      if issubclass(cls, ImageTransform):
        if pool is None: raise RuntimeError("image transform selected but image worker pool was not started")
        state.image_futures.add(pool.submit(image_worker_job, (epoch, sample, cls.__name__, strength, result_shm.name, count)))
      else:
        state.tensor_jobs.append((sample, cls.__name__, strength))
    return state

  def finish_epoch(state: _EpochState) -> None:
    print("Saving...", flush=True)
    _assemble_and_save(state.result_shm, count, dataset_location, state.epoch)
    print("Done.", flush=True)
    _close_unlink(state.result_shm)
    del inflight[state.epoch]

  try:
    if any(issubclass(cls, ImageTransform) for cls in transform_classes):
      pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=init_image_worker,
        initargs=(base_img_shm.name, base_lbl_shm.name, count),
      )

    while next_epoch_idx < len(epoch_ids) or inflight:
      while next_epoch_idx < len(epoch_ids) and len(inflight) < max_inflight_epochs:
        epoch = epoch_ids[next_epoch_idx]
        next_epoch_idx += 1
        inflight[epoch] = admit(epoch)

      ran_tensor = False
      for state in inflight.values():
        if len(state.tensor_jobs) == 0: continue
        sample, transform_name, strength = state.tensor_jobs.pop(0)
        transform_cls = TRANSFORMATIONS[transform_name]
        if not issubclass(transform_cls, TensorTransform):
          raise TypeError(f"expected TensorTransform, got {transform_name}")
        transform = transform_cls(strength)
        image, mask = aug.run_transform(sample, transform)
        image.realize(mask)
        _write_tensor_result(state.result_shm, count, sample, image, mask)
        state.done += 1
        ran_tensor = True
        print(f"epoch {state.epoch}: {state.done}/{count} samples", flush=True)
        break

      all_futures = {fut: state for state in inflight.values() for fut in state.image_futures}
      if all_futures:
        done, _ = wait(all_futures.keys(), timeout=(0 if ran_tensor else None), return_when=FIRST_COMPLETED)
        for fut in done:
          state = all_futures[fut]
          state.image_futures.discard(fut)
          sample_epoch, sample, err = fut.result()
          if err is not None:
            raise RuntimeError(f"image worker failed on epoch {sample_epoch} sample {sample}: {err}")
          state.done += 1
          print(f"epoch {state.epoch}: {state.done}/{count} samples", flush=True)

      for state in list(inflight.values()):
        if state.done >= state.pending and len(state.image_futures) == 0 and len(state.tensor_jobs) == 0:
          finish_epoch(state)

  finally:
    if pool is not None: pool.shutdown(wait=True, cancel_futures=True)
    for state in list(inflight.values()):
      _close_unlink(state.result_shm)
    _close_unlink(base_img_shm)
    _close_unlink(base_lbl_shm)
