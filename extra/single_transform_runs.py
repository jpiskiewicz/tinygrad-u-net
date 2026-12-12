#!/usr/bin/env python3

import os
import shutil
import subprocess
import sys
from pathlib import Path

from tinygrad_unet.dataset import TRANSFORMATIONS


EPOCHS = 50
MAX_STRENGTH = 0.1
ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = Path("compiled_datasets")
RUNS_ROOT = Path("/mnt/pani-dyskietka/dev/imabop/runs")
BASE_FILES = ("train_dataset.safetensors", "val_dataset.safetensors")


def transform_slug(name: str) -> str:
  slug = ""
  for i, char in enumerate(name):
    if char.isupper() and i > 0: slug += "-"
    slug += char.lower()
  return slug


def strength_token(strength: float) -> str: return f"{strength:g}".replace(".", "_")


def dataset_name(transform: str, epochs: int = EPOCHS, strength: float = MAX_STRENGTH) -> str:
  return f"{epochs}-{transform_slug(transform)}-{strength_token(strength)}"


def run(cmd: list[str]) -> None:
  print("+ " + " ".join(cmd), flush=True)
  subprocess.run(cmd, check=True)


def compile_base(directory: Path) -> None:
  print(f"Compiling shared base split into {directory}...", flush=True)
  run([sys.executable, str(ROOT / "scripts" / "dataset.py"), "-d", str(directory)])


def copy_base(source: Path, destination: Path) -> None:
  print(f"Copying base split to {destination}...", flush=True)
  destination.mkdir(parents=True, exist_ok=True)
  for name in BASE_FILES: shutil.copy2(source / name, destination / name)


def augment(directory: Path, transform: str) -> None:
  print(f"Augmenting {directory.name} with {transform} at max strength {MAX_STRENGTH}...", flush=True)
  run([
    sys.executable, str(ROOT / "scripts" / "augument.py"),
    "-d", str(directory / "train_dataset.safetensors"),
    "-m", str(MAX_STRENGTH),
    "-t", transform,
    str(EPOCHS),
  ])


def train(directory: Path) -> None:
  print(f"Training {directory.name} for {EPOCHS} epochs into {RUNS_ROOT}/...", flush=True)
  run([
    sys.executable, str(ROOT / "scripts" / "train.py"),
    directory.name,
    "-e", str(EPOCHS),
    "-d", str(directory / "train_dataset.safetensors"),
    "-r", str(RUNS_ROOT),
  ])


def main() -> None:
  os.chdir(ROOT)
  transforms = list(TRANSFORMATIONS)
  directories = [DATASETS_ROOT / dataset_name(name) for name in transforms]
  print("Datasets:", flush=True)
  for name, directory in zip(transforms, directories): print(f"  {name}: {directory}")
  print(f"Runs: {RUNS_ROOT}/<dd-mm-yyyy>-<dataset name>", flush=True)

  compile_base(directories[0])
  for directory in directories[1:]: copy_base(directories[0], directory)
  for name, directory in zip(transforms, directories): augment(directory, name)
  for directory in directories: train(directory)
  print("Finished single-transform datasets and training runs.", flush=True)


if __name__ == "__main__": main()
