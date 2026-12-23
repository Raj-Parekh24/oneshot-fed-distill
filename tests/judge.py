"""Hidden Judge: scores two MobileNetV2 weight files. Runs no submitted code."""
import json
import os
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), "/opt/osfd"]
import osfd_models  # noqa: E402
import scoring  # noqa: E402

SUBMISSION = pathlib.Path(os.environ.get("OSFD_SUBMISSION", "/workspace/osfd/submission"))
REWARD = pathlib.Path(os.environ.get("OSFD_REWARD", "/logs/verifier/reward.json"))
DEVICE = torch.device(os.environ.get("OSFD_DEVICE", "cuda"))


def load_test(track):
  d = HERE / "data" / track
  xs = [np.load(f, allow_pickle=False)["x"] for f in sorted(d.glob("images_*.npz"))]
  meta = np.load(d / "labels.npz", allow_pickle=False)
  return torch.from_numpy(np.concatenate(xs)), meta["y"], meta["mean"], meta["std"]


def score(track):
  f = SUBMISSION / f"{track}.npz"
  if f.is_symlink() or not f.is_file():
    return None, "missing file"
  with open(f, "rb") as h:
    raw = h.read(scoring.MAX_NPZ_BYTES + 1)
  s = osfd_models.track_spec(track)
  student = osfd_models.make_student(s["num_classes"], s["img_sz"]).to(DEVICE, memory_format=torch.channels_last)
  x, y, mean, std = load_test(track)
  r, _ = scoring.judge_npz_v2(raw, student, x, y, mean, std, bs=256 if s["img_sz"] == 200 else 512)
  return (r["macro_ap_prob"], "ok") if r.get("valid") else (None, r.get("reason", "invalid"))


def main():
  got = {t: score(t) for t in ("fed_isic2019", "cifar100")}
  bad = {t: why for t, (v, why) in got.items() if v is None}
  if bad:
    print("UNSCORED: " + "; ".join(f"{t}: {w}" for t, w in bad.items()))
    return
  reward = round(float(np.mean([v for v, _ in got.values()])), 4)
  for t, (v, _) in got.items():
    print(f"{t}: {v:.4f}")
  print(f"score (mean of both tracks): {reward:.4f}")
  REWARD.parent.mkdir(parents=True, exist_ok=True)
  REWARD.write_text(json.dumps({"reward": reward}))


if __name__ == "__main__":
  main()
