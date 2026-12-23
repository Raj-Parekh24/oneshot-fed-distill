"""Teacher and student architectures."""
import json
import os
import pathlib
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

ASSETS = pathlib.Path(os.environ.get("OSFD_ASSETS", "/opt/osfd/assets"))


def seed_all(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)


class _BasicBlock(nn.Module):
  def __init__(self, ic, oc, stride=1):
    super().__init__()
    self.c1 = nn.Conv2d(ic, oc, 3, stride, 1, bias=False)
    self.b1 = nn.BatchNorm2d(oc)
    self.c2 = nn.Conv2d(oc, oc, 3, 1, 1, bias=False)
    self.b2 = nn.BatchNorm2d(oc)
    self.sc = nn.Sequential(nn.Conv2d(ic, oc, 1, stride, bias=False), nn.BatchNorm2d(oc)) if (stride != 1 or ic != oc) else nn.Identity()

  def forward(self, x):
    o = F.relu(self.b1(self.c1(x)), inplace=True)
    o = self.b2(self.c2(o))
    return F.relu(o + self.sc(x), inplace=True)


class SmallResNet(nn.Module):
  def __init__(self, layers, num_classes, stem_stride=1):
    super().__init__()
    self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, stem_stride, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
    self.in_c = 64
    self.l1 = self._mk(64, layers[0], 1)
    self.l2 = self._mk(128, layers[1], 2)
    self.l3 = self._mk(256, layers[2], 2)
    self.l4 = self._mk(512, layers[3], 2)
    self.fc = nn.Linear(512, num_classes)

  def _mk(self, oc, n, s):
    blk = [_BasicBlock(self.in_c, oc, s)]
    self.in_c = oc
    for _ in range(1, n):
      blk.append(_BasicBlock(oc, oc, 1))
    return nn.Sequential(*blk)

  def forward(self, x):
    x = self.l4(self.l3(self.l2(self.l1(self.stem(x)))))
    return self.fc(x.mean(dim=(2, 3)))


class _WRNBlock(nn.Module):
  def __init__(self, ic, oc, stride):
    super().__init__()
    self.b1 = nn.BatchNorm2d(ic)
    self.c1 = nn.Conv2d(ic, oc, 3, stride, 1, bias=False)
    self.b2 = nn.BatchNorm2d(oc)
    self.c2 = nn.Conv2d(oc, oc, 3, 1, 1, bias=False)
    self.sc = nn.Conv2d(ic, oc, 1, stride, bias=False) if (ic != oc or stride != 1) else nn.Identity()

  def forward(self, x):
    o = F.relu(self.b1(x), inplace=False)
    r = self.sc(o) if not isinstance(self.sc, nn.Identity) else x
    o = self.c2(F.relu(self.b2(self.c1(o)), inplace=True))
    return o + r


class SmallWRN16_2(nn.Module):
  def __init__(self, num_classes, stem_stride=1):
    super().__init__()
    self.c0 = nn.Conv2d(3, 16, 3, stem_stride, 1, bias=False)
    self.g1 = nn.Sequential(_WRNBlock(16, 32, 1), _WRNBlock(32, 32, 1))
    self.g2 = nn.Sequential(_WRNBlock(32, 64, 2), _WRNBlock(64, 64, 1))
    self.g3 = nn.Sequential(_WRNBlock(64, 128, 2), _WRNBlock(128, 128, 1))
    self.bn = nn.BatchNorm2d(128)
    self.fc = nn.Linear(128, num_classes)

  def forward(self, x):
    x = F.relu(self.bn(self.g3(self.g2(self.g1(self.c0(x))))), inplace=True)
    return self.fc(x.mean(dim=(2, 3)))


class SmallVGG(nn.Module):
  def __init__(self, cfg, num_classes, stem_stride=1):
    super().__init__()
    layers, ic, first = [], 3, True
    for v in cfg:
      if v == "M":
        layers.append(nn.MaxPool2d(2, 2))
      else:
        s = stem_stride if first else 1
        first = False
        layers += [nn.Conv2d(ic, v, 3, s, 1, bias=False), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
        ic = v
    self.vgg_feats = nn.Sequential(*layers)
    self.fc = nn.Linear(ic, num_classes)

  def forward(self, x):
    return self.fc(self.vgg_feats(x).mean(dim=(2, 3)))


SMALL = {
    "resnet18": lambda k, s: SmallResNet([2, 2, 2, 2], k, s),
    "resnet34": lambda k, s: SmallResNet([3, 4, 6, 3], k, s),
    "wrn16_2": lambda k, s: SmallWRN16_2(k, s),
    "vgg11_bn": lambda k, s: SmallVGG([64, "M", 128, "M", 256, 256, "M", 512, 512, 512, 512], k, s),
    "vgg8_bn": lambda k, s: SmallVGG([64, "M", 128, "M", 256, "M", 512, 512], k, s),
}


def make_teacher(arch: str, num_classes: int, img_sz: int) -> nn.Module:
  if img_sz != 200:
    return SMALL[arch](num_classes, 1 if img_sz == 32 else 2)
  m = getattr(tvm, arch)(weights=None)
  if arch == "densenet121":
    m.classifier = nn.Linear(m.classifier.in_features, num_classes)
  else:
    m.fc = nn.Linear(m.fc.in_features, num_classes)
  if arch == "shufflenet_v2_x1_0":
    m.register_forward_pre_hook(lambda _m, inp: (inp[0].contiguous(),))
  return m


def make_student(num_classes: int, img_sz: int) -> nn.Module:
  if img_sz == 200:
    m = tvm.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m
  s2 = 1 if img_sz == 32 else 2
  irs = [[1, 16, 1, 1], [6, 24, 2, s2], [6, 32, 3, 2], [6, 64, 4, 2], [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]]
  m = tvm.mobilenet_v2(weights=None, num_classes=num_classes, inverted_residual_setting=irs)
  m.features[0][0].stride = (1, 1)
  return m


def load_npz_state(path) -> dict:
  with np.load(path, allow_pickle=False) as z:
    return {k: torch.from_numpy(z[k].copy()) for k in z.files}


def track_spec(track: str) -> dict:
  return json.loads((ASSETS / "tracks.json").read_text())[track]


def load_track(track: str, device: torch.device) -> dict:
  """Returns everything the agent is given for one track."""
  s = track_spec(track)
  teachers = []
  for i, arch in enumerate(s["archs"]):
    t = make_teacher(arch, s["num_classes"], s["img_sz"])
    t.load_state_dict(load_npz_state(ASSETS / track / f"teacher_{i}_{arch}.npz"), strict=True)
    t = t.to(device) if arch == "shufflenet_v2_x1_0" else t.to(device, memory_format=torch.channels_last)
    t.eval()
    for p in t.parameters():
      p.requires_grad_(False)
    teachers.append(t)
  backbone = load_npz_state(ASSETS / "mobilenet_v2_backbone.npz")

  def make_student_fn(pretrained: bool = True, seed: int = 0) -> nn.Module:
    seed_all(seed)
    m = make_student(s["num_classes"], s["img_sz"]).to(device, memory_format=torch.channels_last)
    if pretrained:
      inc = m.load_state_dict(backbone, strict=False)
      assert set(inc.missing_keys) == {"classifier.1.weight", "classifier.1.bias"} and not inc.unexpected_keys
      seed_all(seed + 900)
      m.classifier[1] = nn.Linear(m.classifier[1].in_features, s["num_classes"]).to(device)
    return m

  proxy = np.concatenate([np.load(f, allow_pickle=False)["x"] for f in sorted((ASSETS / "proxy").glob("*.npz"))])
  return {
      "track_name": track, "teachers": teachers, "teacher_archs": list(s["archs"]),
      "n_m": np.array(s["n_m"], np.int64), "g_diag": np.array(s["g_diag"], np.float64),
      "blood_u8_cpu": torch.from_numpy(proxy), "img_sz": s["img_sz"], "num_classes": s["num_classes"],
      "norm_kind": s["norm_kind"], "make_student_fn": make_student_fn, "device": device,
  }
