#!/usr/bin/env python3

"""
This script runs in the background at the same time the train script runs
and performs TrivialAugument on the input dataset.
It saves it then in the location from which the train script picks it up.

Epochs are independent, so they can be generated in parallel with a process pool.
Within-epoch work stays sequential: TrivialAugument uses tinygrad Device / TinyJit
state that is not safe to share across threads or fork.
"""

from __future__ import annotations

import os
from argparse import ArgumentParser, ArgumentTypeError
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from random import getrandbits, random

from tinygrad.nn.state import safe_save
from tinygrad_unet.dataset import (
  TRAIN_DATASET,
  TRANSFORMATIONS,
  TransformClass,
  TrivialAugument,
  augumented_dataset_path,
  load_dataset,
  run_augument_epoch,
)


def parse_transformations(value: str) -> list[TransformClass]:
  names = [name.strip() for name in value.split(",") if name.strip()]
  if len(names) == 0: raise ArgumentTypeError("expected a comma-separated list of transformations")
  lookup = {name.lower(): transform for name, transform in TRANSFORMATIONS.items()}
  unknown = [name for name in names if name.lower() not in lookup]
  if len(unknown) > 0:
    choices = ", ".join(TRANSFORMATIONS)
    raise ArgumentTypeError(f"unknown transformation(s): {', '.join(unknown)}; choose from {choices}")
  return list(dict.fromkeys(lookup[name.lower()] for name in names))


def parse_workers(value: str) -> int:
  workers = int(value)
  if workers < 1: raise ArgumentTypeError("workers must be >= 1")
  return workers


def default_workers(epoch_count: int) -> int:
  if epoch_count <= 0: return 1
  return min(os.cpu_count() or 1, epoch_count)


if __name__ == "__main__":
  argument_parser = ArgumentParser(
    prog="Dataset augumentation script",
    description="This script runs a randomly chosen transform with random strength on every image - label pair in the dataset."
  )
  argument_parser.add_argument("-d", "--dataset-location", default=TRAIN_DATASET)
  argument_parser.add_argument("-s", "--start-epoch", type=int, default=2)
  argument_parser.add_argument("-m", "--max-transform-strength", type=float, default=1.0, help="Sample each transform's strength uniformly from [0, this value]. 1 is the historical maximum.")
  argument_parser.add_argument("-t", "--transformations", type=parse_transformations, help=f"Comma-separated list of enabled transformations ({', '.join(TRANSFORMATIONS)}). Defaults to all.")
  argument_parser.add_argument(
    "-w", "--workers",
    type=parse_workers,
    default=None,
    help="Process-pool size for parallel epoch generation (spawn). Default: min(CPU count, epoch count). Use 1 for the original sequential behavior.",
  )
  argument_parser.add_argument("epochs", type=int)
  args = argument_parser.parse_args()
  if args.max_transform_strength < 0: argument_parser.error("max transform strength must be >= 0")

  epochs = int(args.epochs)
  epoch_list = list(range(args.start_epoch, epochs + 1))
  workers = default_workers(len(epoch_list)) if args.workers is None else min(args.workers, max(len(epoch_list), 1))
  transformation_names = None if args.transformations is None else [t.__name__ for t in args.transformations]

  if workers <= 1 or len(epoch_list) <= 1:
    # Sequential path preserves the original shared RNG stream across epochs.
    dataset = TrivialAugument(load_dataset(args.dataset_location), lambda: random() * args.max_transform_strength, transformations=args.transformations)
    for i in epoch_list:
      print(f"Generating dataset for epoch {i}...")
      images, labels = dataset.augument()
      print("Saving...")
      safe_save({ "images": images, "labels": labels }, augumented_dataset_path(args.dataset_location, i))
      print("Done.")
  else:
    # One process per concurrent epoch: fresh tinygrad device state, distinct RNG seed per epoch.
    base_seed = getrandbits(31)
    ctx = get_context("spawn")
    print(f"Generating {len(epoch_list)} epoch dataset(s) with {workers} worker process(es)...")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as executor:
      futures = [
        executor.submit(
          run_augument_epoch,
          epoch,
          args.dataset_location,
          args.max_transform_strength,
          transformation_names,
          base_seed,
        )
        for epoch in epoch_list
      ]
      for future in as_completed(futures):
        future.result()

  print(f"TrivialAugument script completed. Dataset is ready for {epochs} epochs.")
