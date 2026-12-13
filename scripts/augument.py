#!/usr/bin/env python3

"""
This script runs in the background at the same time the train script runs
and performs TrivialAugument on the input dataset.
It saves it then in the location from which the train script picks it up.
"""

from tinygrad_unet.dataset import TRAIN_DATASET, TRANSFORMATIONS, TransformClass
from tinygrad_unet.dataset.augument_pipeline import default_workers, run_augument_pipeline
from argparse import ArgumentParser, ArgumentTypeError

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


if __name__ == "__main__":
  argument_parser = ArgumentParser(
    prog="Dataset augumentation script",
    description="This script runs a randomly chosen transform with random strength on every image - label pair in the dataset."
  )
  argument_parser.add_argument("-d", "--dataset-location", default=TRAIN_DATASET)
  argument_parser.add_argument("-s", "--start-epoch", type=int, default=2)
  argument_parser.add_argument("-m", "--max-transform-strength", type=float, default=1.0, help="Sample each transform's strength uniformly from [0, this value]. 1 is the historical maximum.")
  argument_parser.add_argument("-t", "--transformations", type=parse_transformations, help=f"Comma-separated list of enabled transformations ({', '.join(TRANSFORMATIONS)}). Defaults to all.")
  argument_parser.add_argument("-w", "--workers", type=parse_workers, default=None, help="CPU process-pool size for ImageTransform jobs (spawn). Default: CPU count. TensorTransforms run sequentially in the main process.")
  argument_parser.add_argument("epochs", type=int)
  args = argument_parser.parse_args()
  if args.max_transform_strength < 0: argument_parser.error("max transform strength must be >= 0")
  workers = default_workers() if args.workers is None else args.workers
  run_augument_pipeline(
    dataset_location=args.dataset_location,
    start_epoch=args.start_epoch,
    epochs=int(args.epochs),
    max_transform_strength=args.max_transform_strength,
    transformations=args.transformations,
    workers=workers,
  )
  print(f"TrivialAugument script completed. Dataset is ready for {int(args.epochs)} epochs.")
