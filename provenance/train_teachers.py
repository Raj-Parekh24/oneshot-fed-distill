"""How the teacher files were made. Kept for traceability; the task does not run it.

Needs a GPU, pyarrow and Pillow, the public datasets and torchvision ImageNet weights:
  python train_teachers.py <data_dir> <weights_dir> <out_dir>
data_dir: fed_isic2019_train.parquet, cifar-100-python.tar.gz
"""
import io
import math
import pathlib
import pickle
import random
import re
import sys
import tarfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "environment/assets"))
import osfd_models as M  # noqa: E402
from osfd_models import seed_all  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42
FLAMBY_ALPHA = [5.5813, 2.0472, 7.0204, 26.1194, 9.5369, 101.0707, 92.5224, 38.3443]
IM_MEAN_NP = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IM_STD_NP = np.array([0.229, 0.224, 0.225], dtype=np.float32)
C100_MEAN = np.array([0.5071, 0.4867, 0.4408], np.float32)
C100_STD = np.array([0.2675, 0.2565, 0.2761], np.float32)
ISIC_ARCHS = {
    "resnet50": "resnet50-11ad3fa6.pth", "densenet121": "densenet121-a639ec97.pth", "resnet34": "resnet34-b627a593.pth",
    "regnet_y_400mf": "regnet_y_400mf-e6988f5f.pth", "resnet18": "resnet18-f37072fd.pth", "shufflenet_v2_x1_0": "shufflenetv2_x1-5666bf0f80.pth",
}
SMALL_ARCHS = ["resnet18", "resnet34", "wrn16_2", "vgg11_bn", "vgg8_bn"]
DENSENET_PAT = re.compile(r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$")


def set_cos_lr(opt, step: int, total: int, base_lr: float, warmup_frac: float = 0.05, min_ratio: float = 0.01):
  w = int(total * warmup_frac)
  if w > 0 and step < w:
    lr = base_lr * float(step + 1) / float(w)
  else:
    prog = float(step - w) / float(max(1, total - w))
    lr = base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
  for pg in opt.param_groups:
    pg["lr"] = lr


def _decode_isic(b: bytes) -> np.ndarray:
  with Image.open(io.BytesIO(b)) as im:
    im = im.convert("RGB")
    w, h = im.size
    if min(w, h) != 224:
      sc = 224.0 / float(min(w, h))
      nw, nh = max(224, int(round(w * sc))), max(224, int(round(h * sc)))
      im = im.resize((nw, nh), Image.BILINEAR)
    else:
      nw, nh = w, h
    l, t = (nw - 224) // 2, (nh - 224) // 2
    return np.asarray(im.crop((l, t, l + 224, t + 224)), dtype=np.uint8)


def make_norm_tensors(mean_np, std_np):
  return (
      torch.tensor(mean_np, device=DEVICE, dtype=torch.float32).view(1, 3, 1, 1),
      torch.tensor(std_np, device=DEVICE, dtype=torch.float32).view(1, 3, 1, 1),
  )


def aug_isic(x_u8: torch.Tensor, mean_t, std_t) -> torch.Tensor:
  b = x_u8.shape[0]
  x = x_u8.float().mul_(1.0 / 255.0)
  ang = (torch.rand(b, device=DEVICE) * 2.0 - 1.0) * (50.0 * math.pi / 180.0)
  sc = 1.0 + (torch.rand(b, device=DEVICE) * 2.0 - 1.0) * 0.07
  fx = torch.where(torch.rand(b, device=DEVICE) < 0.5, -1.0, 1.0)
  fy = torch.where(torch.rand(b, device=DEVICE) < 0.5, -1.0, 1.0)
  cr = (200.0 / 224.0) / sc
  ca, sa = torch.cos(ang), torch.sin(ang)
  mt = 24.0 / 224.0
  th = torch.empty((b, 2, 3), device=DEVICE)
  th[:, 0, 0] = fx * cr * ca; th[:, 0, 1] = -fx * cr * sa; th[:, 0, 2] = (torch.rand(b, device=DEVICE) * 2 - 1) * mt
  th[:, 1, 0] = fy * cr * sa; th[:, 1, 1] = fy * cr * ca; th[:, 1, 2] = (torch.rand(b, device=DEVICE) * 2 - 1) * mt
  grid = F.affine_grid(th, (b, 3, 200, 200), align_corners=False)
  x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
  con = 1.0 + (torch.rand(b, 1, 1, 1, device=DEVICE) * 2 - 1) * 0.10
  bri = (torch.rand(b, 1, 1, 1, device=DEVICE) * 2 - 1) * 0.15
  x = (x * con + bri).clamp_(0.0, 1.0)
  return ((x - mean_t) / std_t).to(memory_format=torch.channels_last)


def train_sup_isic(model, x_u8_gpu, y_gpu, idx_gpu, epochs, bs, lr, seed):
  seed_all(seed)
  t0 = time.time()
  mt, st = make_norm_tensors(IM_MEAN_NP, IM_STD_NP)
  alpha_t = torch.tensor(FLAMBY_ALPHA, device=DEVICE, dtype=torch.float32)
  n = idx_gpu.shape[0]
  bs_eff = min(bs, 64) if n < 800 else bs
  spe = max(1, n // bs_eff)
  total = epochs * spe
  opt = torch.optim.Adam(model.parameters(), lr=lr)
  g = torch.Generator(device=DEVICE).manual_seed(seed + 13)
  model.train()
  step = 0
  for _ in range(epochs):
    perm = idx_gpu[torch.randperm(n, generator=g, device=DEVICE)]
    for s in range(0, spe * bs_eff, bs_eff):
      bi = perm[s : s + bs_eff]
      xb = aug_isic(x_u8_gpu[bi], mt, st)
      yb = y_gpu[bi]
      set_cos_lr(opt, step, total, lr, warmup_frac=0.05, min_ratio=0.05)
      opt.zero_grad(set_to_none=True)
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lo = model(xb)
      logpt = F.log_softmax(lo.float(), dim=1).gather(1, yb.view(-1, 1)).view(-1)
      loss = (-((1.0 - logpt.exp()) ** 2.0) * alpha_t.gather(0, yb) * logpt).mean()
      loss.backward()
      opt.step()
      step += 1
  return time.time() - t0


@torch.no_grad()
def compute_gdiag(model, x_u8_gpu, idx_gpu, mt, st, num_classes, is_isic=False, bs=256) -> np.ndarray:
  model.eval()
  acc = torch.zeros(num_classes, device=DEVICE, dtype=torch.float64)
  n = idx_gpu.shape[0]
  for s in range(0, n, bs):
    xb = x_u8_gpu[idx_gpu[s : s + bs]]
    if is_isic:
      xb = xb[:, :, 12:212, 12:212]
    xb = ((xb.float().mul_(1.0 / 255.0) - mt) / st).to(memory_format=torch.channels_last)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
      p = F.softmax(model(xb).float(), dim=1)
    acc += (p * (1.0 - p)).double().sum(dim=0)
  return (acc / float(n)).cpu().numpy()


def aug_v2(x: torch.Tensor, pad: int, hflip: bool, vflip: bool, per_img: bool = False) -> torch.Tensor:
  b, _, h, w = x.shape
  if pad > 0:
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    if per_img:
      out = torch.empty_like(x)
      step = max(1, b // 8)
      for s in range(0, b, step):
        e = min(b, s + step)
        dy, dx = random.randint(0, 2 * pad), random.randint(0, 2 * pad)
        out[s:e] = xp[s:e, :, dy : dy + h, dx : dx + w]
      x = out
    else:
      dy, dx = random.randint(0, 2 * pad), random.randint(0, 2 * pad)
      x = xp[:, :, dy : dy + h, dx : dx + w]
  if hflip:
    x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.5, x.flip(-1), x)
  if vflip:
    x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.5, x.flip(-2), x)
  return x.to(memory_format=torch.channels_last)


def train_sup_small_v2(model, x_u8_gpu, y_gpu, idx_gpu, mt, st, epochs, bs, lr, seed, pad, hflip, vflip, min_steps=600):
  seed_all(seed)
  t0 = time.time()
  n = idx_gpu.shape[0]
  bs_eff = min(bs, 128) if n < 1500 else bs
  total = max(min_steps, epochs * max(1, n // bs_eff))
  opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
  g = torch.Generator(device=DEVICE).manual_seed(seed + 19)
  model.train()
  perm, pos = None, 0
  for step in range(total):
    if perm is None or pos + bs_eff > n:
      perm = idx_gpu[torch.randperm(n, generator=g, device=DEVICE)]
      pos = 0
    bi = perm[pos : pos + bs_eff]; pos += bs_eff
    xb = (x_u8_gpu[bi].float().mul_(1.0 / 255.0) - mt) / st
    xb = aug_v2(xb, pad=pad, hflip=hflip, vflip=vflip, per_img=True)
    set_cos_lr(opt, step, total, lr, warmup_frac=0.05, min_ratio=0.01)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
      lo = model(xb)
    F.cross_entropy(lo.float(), y_gpu[bi]).backward()
    opt.step()
  return time.time() - t0


def dirichlet_partition_rint(y: np.ndarray, m: int, alpha: float, seed: int, min_size: int = 1000) -> list[np.ndarray]:
  rng = np.random.default_rng(seed)
  k = int(y.max()) + 1
  for _ in range(100):
    buckets = [[] for _ in range(m)]
    for c in range(k):
      idx = np.where(y == c)[0].copy()
      rng.shuffle(idx)
      p = rng.dirichlet(np.full(m, alpha))
      cuts = np.clip(np.rint(np.cumsum(p)[:-1] * len(idx)).astype(int), 0, len(idx))
      for j, part in enumerate(np.split(idx, cuts)):
        buckets[j].append(part)
    out = [np.sort(np.concatenate(b)) for b in buckets]
    if min(len(r) for r in out) >= min_size:
      return out
  raise RuntimeError("dirichlet_partition_rint failed")


def isic_teacher(arch, weights_dir, seed):
  m = getattr(tvm, arch)(weights=None)
  sd = torch.load(weights_dir / ISIC_ARCHS[arch], map_location="cpu", weights_only=False)
  if arch == "densenet121":
    for k in list(sd):
      hit = DENSENET_PAT.match(k)
      if hit:
        sd[hit.group(1) + hit.group(2)] = sd.pop(k)
  m.load_state_dict(sd)
  seed_all(seed + 700)
  if arch == "densenet121":
    m.classifier = nn.Linear(m.classifier.in_features, 8)
  else:
    m.fc = nn.Linear(m.fc.in_features, 8)
  if arch == "shufflenet_v2_x1_0":
    m.register_forward_pre_hook(lambda _m, inp: (inp[0].contiguous(),))
    return m.to(DEVICE)
  return m.to(DEVICE, memory_format=torch.channels_last)


def main():
  import pyarrow.parquet as pq
  data, weights, out = (pathlib.Path(a) for a in sys.argv[1:4])
  out.mkdir(parents=True, exist_ok=True)
  tbl = pq.read_table(data / "fed_isic2019_train.parquet")
  x = torch.from_numpy(np.stack([_decode_isic(r["bytes"]) for r in tbl["image"].to_pylist()]).transpose(0, 3, 1, 2)).to(DEVICE)
  y_np, c = np.array(tbl["label"].to_pylist(), np.int64), np.array(tbl["center"].to_pylist(), np.int64)
  y, (mt, st) = torch.from_numpy(y_np).to(DEVICE), make_norm_tensors(IM_MEAN_NP, IM_STD_NP)
  for i, arch in enumerate(ISIC_ARCHS):
    idx = torch.from_numpy(np.where(c == i)[0]).to(DEVICE)
    t = isic_teacher(arch, weights, SEED + 10 * (i + 1))
    train_sup_isic(t, x, y, idx, 18 if len(idx) >= 800 else 22, 128, 7e-4, SEED + i)
    torch.save({"sd": t.state_dict(), "n": len(idx), "g_diag": compute_gdiag(t, x, idx, mt, st, 8, is_isic=True)}, out / f"fed_isic2019_{i}_{arch}.pt")
  with tarfile.open(data / "cifar-100-python.tar.gz") as tf:
    tr = pickle.load(tf.extractfile("cifar-100-python/train"), encoding="bytes")
  x = torch.from_numpy(tr[b"data"].reshape(-1, 3, 32, 32).copy()).to(DEVICE)
  y_np = np.asarray(tr[b"fine_labels"], np.int64)
  y, (mt, st) = torch.from_numpy(y_np).to(DEVICE), make_norm_tensors(C100_MEAN, C100_STD)
  for i, (arch, part) in enumerate(zip(SMALL_ARCHS, dirichlet_partition_rint(y_np, 5, 0.1, 42, min_size=1000))):
    idx = torch.from_numpy(part).to(DEVICE)
    seed_all(SEED + 10 * (i + 1))
    t = M.make_teacher(arch, 100, 32).to(DEVICE, memory_format=torch.channels_last)
    train_sup_small_v2(t, x, y, idx, mt, st, 60, 256, 0.1, 42 + i, 4, True, False)
    torch.save({"sd": t.state_dict(), "n": len(idx), "g_diag": compute_gdiag(t, x, idx, mt, st, 100)}, out / f"cifar100_{i}_{arch}.pt")


if __name__ == "__main__":
  main()
