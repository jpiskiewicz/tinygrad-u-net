#!/usr/bin/env python3

"""
This script runs in the background at the same time the train script runs
and performs TrivialAugument on the input dataset.
It saves it then in the location from which the train script picks it up.
"""

from tinygrad_unet.dataset import TRAIN_DATASET, TRANSFORMATIONS, TransformClass, load_dataset, TrivialAugument
from tinygrad.nn.state import safe_save
from argparse import ArgumentParser, ArgumentTypeError
from random import random

def parse_transformations(value: str) -> list[TransformClass]:
  names = [name.strip() for name in value.split(",") if name.strip()]
  if len(names) == 0: raise ArgumentTypeError("expected a comma-separated list of transformations")
  lookup = {name.lower(): transform for name, transform in TRANSFORMATIONS.items()}
  unknown = [name for name in names if name.lower() not in lookup]
  if len(unknown) > 0:
    choices = ", ".join(TRANSFORMATIONS)
    raise ArgumentTypeError(f"unknown transformation(s): {', '.join(unknown)}; choose from {choices}")
  return list(dict.fromkeys(lookup[name.lower()] for name in names))

if __name__ == "__main__":
  argument_parser = ArgumentParser(
    prog="Dataset augumentation script",
    description="This script runs a randomly chosen transform with random strength on every image - label pair in the dataset."
  )
  argument_parser.add_argument("-d", "--dataset-location", default=TRAIN_DATASET)
  argument_parser.add_argument("-s", "--start-epoch", type=int, default=2)
  argument_parser.add_argument("-m", "--max-transform-strength", type=float, default=1.0, help="Sample each transform's strength uniformly from [0, this value]. 1 is the historical maximum.")
  argument_parser.add_argument("-t", "--transformations", type=parse_transformations, help=f"Comma-separated list of enabled transformations ({', '.join(TRANSFORMATIONS)}). Defaults to all.")
  argument_parser.add_argument("epochs", type=int)
  args = argument_parser.parse_args()
  if args.max_transform_strength < 0: argument_parser.error("max transform strength must be >= 0")
  dataset = TrivialAugument(load_dataset(args.dataset_location), lambda: random() * args.max_transform_strength, transformations=args.transformations)
  epochs = int(args.epochs)
  for i in range(args.start_epoch, epochs + 1):
    print(f"Generating dataset for epoch {i}...")
    images, labels = dataset.augument()
    print("Saving...")
    safe_save({ "images": images, "labels": labels }, f"{args.dataset_location.split('.')[0]}_{i}.safetensors")
    print("Done.")
  print(f"TrivialAugument script completed. Dataset is ready for {epochs} epochs.")
