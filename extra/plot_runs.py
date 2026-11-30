#!/usr/bin/env python3

from argparse import ArgumentParser
from pathlib import Path
from typing import TypedDict
import plotille

"""
This tool takes in arbitrary number of paths to train runs and creates a plot
with train loss values from `eval_scores.txt` for each run.
"""


class DataPoints(TypedDict):
  epochs: list[int]
  losses: list[float]
  vals: list[float]


def extract_run_loss(path: Path) -> DataPoints:
  res: DataPoints = { "epochs": [], "losses": [], "vals": [] }
  with open(path / "eval_scores.txt") as f:
    for line in f:
      if not line.strip(): continue
      cols = line.split(", ")
      res["epochs"].append(int(cols[0].split(" ")[1].split("/")[0]))
      res["losses"].append(float(cols[1].split(" ")[2]))
      res["vals"].append(float(cols[2].split(" ")[3]))
  return res
  
  
def get_figure(x_max: int) -> plotille.Figure:
  fig = plotille.Figure()
  fig.width = 60
  fig.height = 30
  fig.set_x_limits(min_=0, max_=x_max)
  fig.set_y_limits(min_=0, max_=1)
  return fig


if __name__ == "__main__":
  parser = ArgumentParser()
  parser.add_argument("paths", type=Path, nargs="+", help="list of directories containing train runs")
  args = parser.parse_args()
  runs = [(path, extract_run_loss(path)) for path in args.paths]
  max_x = max(x for run in runs for x in run[1]["epochs"])
  fig_loss, fig_val = get_figure(max_x), get_figure(max_x)
  for run in runs:
    epoch_number = run[1]["epochs"]
    fig_loss.plot(epoch_number, run[1]["losses"], label=run[0])
    fig_val.plot(epoch_number, run[1]["vals"], label=run[0])
  print(fig_loss.show(legend=True))
  print(fig_val.show(legend=True))