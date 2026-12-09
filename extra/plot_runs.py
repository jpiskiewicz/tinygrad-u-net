#!/usr/bin/env python3

from argparse import ArgumentParser
from pathlib import Path
from typing import TypedDict
import plotille

"""
This tool takes in arbitrary number of paths to train runs and creates a plot
for each metric found in `eval_scores.txt` for each run.
"""


METRICS = [
  "Train Loss",
  "Epoch Validation Dice",
  "Learning rate",
  "Training BCE",
  "Training soft Dice",
  "Training hard Dice",
  "Validation BCE",
  "Validation hard Dice",
  "Validation precision",
  "Validation recall",
]


class MetricSeries(TypedDict):
  epochs: list[int]
  values: list[float]


class DataPoints(TypedDict):
  metrics: dict[str, MetricSeries]


def parse_score_line(line: str) -> tuple[int, dict[str, float]]:
  cols = line.split(", ")
  epoch = int(cols[0].split(" ")[1].split("/")[0])
  values: dict[str, float] = {}
  for col in cols[1:]:
    name, value = col.split(": ", 1)
    values[name] = float(value)
  return epoch, values


def extract_run(path: Path) -> DataPoints:
  res: DataPoints = { "metrics": {name: { "epochs": [], "values": [] } for name in METRICS} }
  with open(path / "eval_scores.txt") as f:
    for line in f:
      if not line.strip(): continue
      epoch, values = parse_score_line(line)
      for name in METRICS:
        if name not in values: continue
        res["metrics"][name]["epochs"].append(epoch)
        res["metrics"][name]["values"].append(values[name])
  return res


def get_figure(x_max: int, y_min: float, y_max: float) -> plotille.Figure:
  fig = plotille.Figure()
  fig.width = 60
  fig.height = 30
  fig.set_x_limits(min_=0, max_=x_max)
  fig.set_y_limits(min_=y_min, max_=y_max)
  return fig


def y_limits(values: list[float]) -> tuple[float, float]:
  lo, hi = min(values), max(values)
  if lo == hi:
    pad = abs(lo) * 0.1 if lo != 0 else 0.1
    return lo - pad, hi + pad
  pad = (hi - lo) * 0.05
  return lo - pad, hi + pad


if __name__ == "__main__":
  parser = ArgumentParser()
  parser.add_argument("paths", type=Path, nargs="+", help="list of directories containing train runs")
  args = parser.parse_args()
  runs = [(path, extract_run(path)) for path in args.paths]
  max_x = max(
    epoch
    for _, data in runs
    for series in data["metrics"].values()
    for epoch in series["epochs"]
  )
  for metric in METRICS:
    series = [(path, data["metrics"][metric]) for path, data in runs if data["metrics"][metric]["values"]]
    if not series: continue
    values = [v for _, data in series for v in data["values"]]
    fig = get_figure(max_x, *y_limits(values))
    for path, data in series:
      fig.plot(data["epochs"], data["values"], label=path)
    print(metric)
    print(fig.show(legend=True))
