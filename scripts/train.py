#!/usr/bin/env python3

from tinygrad import Variable
from tinygrad.tensor import Tensor
from tinygrad.dtype import dtypes
from tinygrad.engine.jit import TinyJit
from tinygrad.nn.optim import Adam, Optimizer
from tinygrad.nn.state import get_parameters, load_state_dict, safe_load, safe_save, get_state_dict
from tinygrad.helpers import tqdm, Context
from tinygrad_unet.net import UNet
from tinygrad_unet.dataset import TRAIN_DATASET, load_dataset
from tinygrad_unet.inference import load_combined_mask, infer_and_overlap
from datetime import datetime
from random import shuffle
from pathlib import Path
import argparse
import json
import glob
import re
import math


EPOCHS = 500
SAVE_BEST_DICE_PREDICTION = False


def validate(model: UNet, dataset: list[Tensor]) -> float:
    """Validate the model by the means of calculating the DICE coefficient"""
    total_dice = 0.0
    l = int(dataset[0].shape[0])
    
    @TinyJit
    def f(example: Tensor, label: Tensor) -> Tensor:
        pred = model(example)
        probs = pred.sigmoid()
        smooth = 1e-6
        return (2.0 * (probs * label).sum() + smooth) / (probs.sum() + label.sum() + smooth)
      
    with Context(TRAINING=0):
      for idx in tqdm(range(l), desc="Validating"): total_dice += f(dataset[0][idx].clone(), dataset[1][idx].clone()).numpy()
      
    return total_dice / l


@TinyJit
def tiny_step(example: Tensor, label: Tensor, model: UNet, optimizer: Optimizer, total_loss: Tensor):
    optimizer.zero_grad()
    logits = model(example)
    
    # Binary crossentropy loss
    bce_loss = logits.binary_crossentropy_logits(label, reduction="mean")

    # Focal loss (based on https://github.com/facebookresearch/fvcore/blob/main/fvcore/nn/focal_loss.py)
    # alpha = 0.999 # This is the weight assigned to the rare class
    # gamma = 3 # This is the focusing factor which decides how important getting right positive predictions is
    # p = logits.sigmoid()
    # bce = logits.binary_crossentropy_logits(label, reduction="none")
    # pt = p * label + (1 - p) * (1 - label)
    # alpha_t = alpha * label + (1 - alpha) * (1 - label)
    # focal_loss = (alpha_t * bce * (1 - pt).pow(gamma)).mean()
    # loss = focal_loss

    # Tversky loss
    # p = logits.sigmoid()
    # alpha = 0.3 # Weight of false-positives
    # beta = 0.7 # Weight of false-negatives
    # s = (p * label).sum()
    # tversky_loss = 1 - s / (s + alpha * (p * (1 - label)).sum() + beta * ((1 - p) * label).sum())
    # loss = tversky_loss

    # Continuous DICE Coefficient (paper: https://www.biorxiv.org/content/10.1101/306977v1)
    # smooth = 1e-6
    # probs = logits.sigmoid()
    # intersect = (probs * label).sum()
    # c = (intersect > 0).where(intersect / ((label * probs.sign()).sum() + smooth), 1)
    # cdice_loss = (label.sum() + probs.sum() == 0).where(0, 1 - (2 * intersect) / (c * label.sum() + probs.sum() + smooth))
    
    # Soft DICE loss
    smooth = 1e-6
    probs = logits.sigmoid()
    intersect = (probs * label).sum()
    dice_loss = 1 - (2 * intersect + smooth) / (probs.sum() + label.sum() + smooth)
    
    loss = bce_loss * 0.5 + dice_loss * 0.5
   
    loss.backward()
    total_loss.assign(total_loss + loss.detach()).realize()
    optimizer.step()


def train_epoch(model: UNet, dataset: list[Tensor], optimizer: Optimizer, beam: bool) -> float:
    """Train for one epoch"""
    
    total_loss = Tensor.zeros(1, dtype=dtypes.float32).contiguous().realize()
    l = int(dataset[0].shape[0])
    indices = list(range(l))
    shuffle(indices)
    
    # Reuse one slice kernel across shuffled indices, including during BEAM tuning.
    sample_index = Variable("sample_index", 0, l - 1)

    with Context(TRAINING=1, BEAM=2 if beam else 0):
      for i in tqdm(indices, desc="Training"):
        idx = sample_index.bind(i)
        example, label = dataset[0][idx].clone(), dataset[1][idx].clone()
        tiny_step(example, label, model, optimizer, total_loss)
        # TODO: Print the gradients here to check whether they are diminishing.
    
    return total_loss.item() / l


def choose_preview_image() -> str | None:
    """Choose the image that contains the mask"""
    with open("training_files.json") as f: examples = json.load(f)
    shuffle(examples)
    for example in examples:
        if (load_combined_mask(example).max() > 0).numpy(): return example
    return None
    

def get_latest_dataset(i: int, dataset_location: str) -> str:
  if i == 1: return dataset_location
  augumented_datasets = glob.glob(f"{dataset_location.split('.')[0]}_*.safetensors")
  if len(augumented_datasets) == 0: return dataset_location
  return sorted(augumented_datasets, key=lambda x: int(re.search(r'_(\d+)', x).group(1)))[:i-1][-1]
    

def load_augumented_dataset(i: int, dataset_location: str) -> list[Tensor]:
  dataset_file = get_latest_dataset(i, dataset_location)
  print(f'For this epoch using the dataset from "{dataset_file}".')
  return load_dataset(dataset_file)
  
  
def update_lr(optimizer, epoch, epochs):
  """Cosine decay"""
  
  lr_max = 1e-4
  lr_min = 1e-5
  
  lr = lr_min + 0.5 * (lr_max - lr_min) * (1 + math.cos(math.pi * epoch / epochs))
  
  optimizer.lr.assign(lr).realize()


def run_training(val: list[Tensor], epochs: int, model_file: str | None, beam: bool, run_name: str, pred_basedir: str = "predictions", dataset_location: str = TRAIN_DATASET, runs_root: str | Path = "runs"):
  run_dir = Path(runs_root) / f"{datetime.now().strftime('%d-%m-%Y')}-{run_name}"
  model = UNet()
  if model_file:
    state = safe_load(model_file)  # Load model checkpoint
    load_state_dict(model, state)
    print(f"Loaded model from {model_file}.")
  optim = Adam(get_parameters(model), 1e-4)
  preview_image = choose_preview_image()
  if preview_image is None:
    print("All masks are empty.")
    return
  dice = 0
  largest_dice = 0
  start_epoch = 1 if model_file is None else int(Path(model_file).name.split("_")[2][:-12]) + 1
  for i in range(start_epoch, epochs+1):
    epoch_msg = f"Epoch {i}/{epochs}"
    print(epoch_msg)
    train = load_augumented_dataset(i, dataset_location)
    train_loss = train_epoch(model, train, optim, beam)
    train_loss_msg = f"Train Loss: {train_loss:.6f}"
    print(train_loss_msg)
    dice = validate(model, val)
    val_msg = ", ".join([epoch_msg, train_loss_msg, f"Epoch Validation Dice: {dice:.6f}\n"])
    print(val_msg)
    scores_path = run_dir / "eval_scores.txt"
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    with open(scores_path, "w" if i == start_epoch else "a") as f: f.write(val_msg)
    if i % 10 == 0:
        with Context(TRAINING=0): infer_and_overlap(model, preview_image, pred_basedir + "/training_validation", i)
    if i % 10 == 0:
        print("Saving the model...")
        p = run_dir / f"model_epoch_{i}.safetensors"
        p.parent.mkdir(parents=True, exist_ok=True)
        safe_save(get_state_dict(model), str(p))
        print("Saved.")
    if dice > largest_dice:
        print("This is the best DICE so far!!!")
        largest_dice = dice
        if SAVE_BEST_DICE_PREDICTION:
            with Context(TRAINING=0): infer_and_overlap(model, preview_image, pred_basedir + "/best_dice", i)
    update_lr(optim, i, epochs)


if __name__ == "__main__":
  argument_parser = argparse.ArgumentParser(
    prog="Training script",
    description="""
      This is the training script. This script loads the validation and training datasets from a default location. It expects to use a different compiled dataset for each epoch but can fall back to the dataset for the latest available epoch if dataset for the current epoch is unavailable.
    """
  )
  argument_parser.add_argument("run_name")
  argument_parser.add_argument("-e", "--epochs", type=int)
  argument_parser.add_argument("-m", "--model-file")
  argument_parser.add_argument("-b", "--beam", type=str.lower, choices=("true", "false", "1", "0"), default="true")
  argument_parser.add_argument("-d", "--dataset", default=TRAIN_DATASET)
  args = argument_parser.parse_args()
  beam = args.beam in ("true", "1")
  val_dataset_location = "/".join(args.dataset.split("/")[:-1]) + "/val_dataset.safetensors"
  print(f"Loading validation dataset from {val_dataset_location}...")
  val = load_dataset(val_dataset_location)
  print("Dataset loaded.")
  run_training(val, args.epochs if args.epochs is not None else EPOCHS, args.model_file, beam, args.run_name, dataset_location=args.dataset)
