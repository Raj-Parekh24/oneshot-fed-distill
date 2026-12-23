"""Runs a method file on one or both tracks and writes the submission files.

Usage: python train.py [--method baseline.py] [--tracks fed_isic2019,cifar100] [--seed 0]
"""
import argparse
import importlib.util
import pathlib
import sys
import time

import torch

sys.path.insert(0, "/opt/osfd")
import osfd_models  # noqa: E402
import osfd_export  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--method", default=str(HERE / "baseline.py"))
  ap.add_argument("--tracks", default="fed_isic2019,cifar100")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--budget_sec", type=float, default=3600.0)
  ap.add_argument("--out", default=str(HERE / "submission"))
  a = ap.parse_args()
  spec = importlib.util.spec_from_file_location("method", a.method)
  method = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(method)
  torch.backends.cuda.matmul.allow_tf32 = True
  torch.backends.cudnn.allow_tf32 = True
  torch.backends.cudnn.benchmark = True
  out = pathlib.Path(a.out)
  out.mkdir(parents=True, exist_ok=True)
  for track in a.tracks.split(","):
    t0 = time.time()
    inputs = osfd_models.load_track(track, torch.device("cuda"))
    osfd_models.seed_all(a.seed)
    student = method.distill_track(**inputs, budget_sec=a.budget_sec, seed=a.seed)
    (out / f"{track}.npz").write_bytes(osfd_export.to_npz_bytes(student))
    print(f"{track}: wrote {out / (track + '.npz')} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
  main()
