"""Self-contained starting baseline for one-shot heterogeneous federated distillation."""
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IM_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _seed_all(seed: int) -> None:
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.cuda.manual_seed_all(seed)


def _set_cos_lr(opt, step: int, total: int, base_lr: float, warmup_frac: float = 0.05, min_ratio: float = 0.01):
  w = int(total * warmup_frac)
  if w > 0 and step < w:
    lr = base_lr * float(step + 1) / float(w)
  else:
    prog = float(step - w) / float(max(1, total - w))
    lr = base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
  for pg in opt.param_groups:
    pg["lr"] = lr


def _client_priors(n_m: np.ndarray, g_diag: np.ndarray) -> np.ndarray:
  nm = n_m.astype(np.float64)
  gn = g_diag / np.maximum(g_diag.sum(axis=1, keepdims=True), 1e-12)
  raw = nm[:, None] * gn
  w_gdn = raw / np.maximum(raw.sum(axis=0, keepdims=True), 1e-12)
  pi_own = w_gdn / np.maximum(w_gdn.sum(axis=1, keepdims=True), 1e-12)
  p = 0.8 * gn + 0.2 * pi_own + 1e-4
  return p / p.sum(axis=1, keepdims=True)


@torch.no_grad()
def _make_pink(n: int, sz: int, seed: int, device: torch.device) -> torch.Tensor:
  _seed_all(seed)
  fy = torch.fft.fftfreq(sz, device=device)[:, None]
  fx = torch.fft.rfftfreq(sz, device=device)[None, :]
  rad = torch.sqrt(fy * fy + fx * fx).clamp_min(1.0 / sz)
  spec = torch.fft.rfft2(torch.randn((n, 3, sz, sz), device=device))
  beta = torch.empty((n, 1, 1, 1), device=device).uniform_(0.8, 2.5)
  filt = rad[None, None].pow(-beta)
  filt[:, :, 0, 0] = 0.0
  img = torch.fft.irfft2(spec * filt, s=(sz, sz))
  mu = img.mean((2, 3), keepdim=True)
  sd = img.std((2, 3), keepdim=True, unbiased=False).clamp_min(1e-5)
  sc = torch.empty((n, 1, 1, 1), device=device).uniform_(0.5, 1.3)
  sh = torch.empty((n, 3, 1, 1), device=device).uniform_(-0.5, 0.5)
  return (((img - mu) / sd) * sc + sh).clamp_(-3.0, 3.0).half()


@torch.no_grad()
def _make_proxy(src_u8_cpu: torch.Tensor, n: int, sz: int, use_im_norm: bool, seed: int, device: torch.device) -> torch.Tensor:
  rng = np.random.default_rng(seed)
  idx = rng.choice(src_u8_cpu.shape[0], size=min(n, src_u8_cpu.shape[0]), replace=False)
  m_tot = len(idx)
  out = torch.empty((m_tot, 3, sz, sz), device=device, dtype=torch.float16)
  if use_im_norm:
    mn, sd = IM_MEAN, IM_STD
  else:
    sub = src_u8_cpu[idx[: min(2000, m_tot)]].float() / 255.0
    mn, sd = sub.mean((0, 2, 3)).numpy(), sub.std((0, 2, 3)).clamp_min(1e-3).numpy()
  mt = torch.tensor(mn, device=device, dtype=torch.float32).view(1, 3, 1, 1)
  st = torch.tensor(sd, device=device, dtype=torch.float32).view(1, 3, 1, 1)
  bs = 256 if sz == 200 else 1024
  for s in range(0, m_tot, bs):
    xb = src_u8_cpu[idx[s : s + bs]].to(device).float().mul_(1.0 / 255.0)
    if xb.shape[-1] != sz:
      mode = "area" if xb.shape[-1] > sz else "bilinear"
      xb = F.interpolate(xb, size=(sz, sz), mode=mode, align_corners=False if mode == "bilinear" else None)
    out[s : s + xb.shape[0]] = ((xb - mt) / st).half()
  return out


class _BNStatsHook:
  def __init__(self, model: nn.Module, eps: float = 1e-2):
    self.model, self.eps, self.handles, self.res = model, eps, [], []

  def __enter__(self):
    eps = self.eps
    for mod in self.model.modules():
      if isinstance(mod, nn.BatchNorm2d) and mod.track_running_stats:
        rm = mod.running_mean.detach().float()
        rv = mod.running_var.detach().float().clamp_min(0.0)
        inv_s = torch.rsqrt(rv + eps)
        lrv = torch.log(rv + eps)
        self.handles.append(mod.register_forward_pre_hook(self._hk(rm, inv_s, lrv, eps)))
    return self

  def _hk(self, rm, inv_s, lrv, eps):
    def _pre(_m, inp):
      a = inp[0]
      mu = a.mean(dim=(0, 2, 3), dtype=torch.float32)
      var = (a - mu.to(a.dtype)[None, :, None, None]).square().mean(dim=(0, 2, 3), dtype=torch.float32)
      z = (mu - rm) * inv_s
      az = z.abs()
      dm = torch.where(az <= 4.0, z.square(), 8.0 * az - 16.0)
      dv = (torch.log(var + eps) - lrv).square()
      self.res.append((dm + dv).mean())
    return _pre

  def clear(self):
    self.res.clear()

  def loss(self):
    return torch.stack(self.res).mean()

  def __exit__(self, *args):
    for h in self.handles:
      h.remove()
    self.handles.clear()
    self.res.clear()


def _tv_l2(x: torch.Tensor) -> torch.Tensor:
  return (x[:, :, :, 1:] - x[:, :, :, :-1]).square().mean() + (x[:, :, 1:, :] - x[:, :, :-1, :]).square().mean()


def _synthesize(teachers, archs, priors, img_sz, rounds, bs, iters, lo_b, hi_b, seed, device):
  _seed_all(seed)
  rng = np.random.default_rng(seed)
  k = priors.shape[1]
  jit = 16 if img_sz == 200 else (6 if img_sz == 64 else 3)
  xs = []
  for r in range(rounds):
    for m, (t, arch) in enumerate(zip(teachers, archs)):
      t.eval()
      chunks = [bs // 2, bs - bs // 2] if (img_sz == 200 and arch == "densenet121" and bs > 32) else [bs]
      for ci, cbs in enumerate(chunks):
        y = torch.from_numpy(rng.choice(k, size=cbs, replace=True, p=priors[m]).astype(np.int64)).to(device)
        stages = [(img_sz // 2, iters // 2, 0.12), (img_sz, iters - iters // 2, 0.06)]
        x = _make_pink(cbs, img_sz // 2, seed * 1000 + r * 100 + m * 7 + ci, device).float().requires_grad_(True)
        with _BNStatsHook(t) as col:
          for si, (ssz, sit, slr) in enumerate(stages):
            if si > 0:
              with torch.no_grad():
                x = F.interpolate(x.detach(), size=(ssz, ssz), mode="bilinear", align_corners=False)
              x.requires_grad_(True)
            opt = torch.optim.Adam([x], lr=slr)
            for it in range(sit):
              _set_cos_lr(opt, it, sit, slr, warmup_frac=0.0, min_ratio=0.05)
              col.clear()
              xin = F.interpolate(x, size=(img_sz, img_sz), mode="bilinear", align_corners=False) if ssz != img_sz else x
              dy, dx = int(rng.integers(-jit, jit + 1)), int(rng.integers(-jit, jit + 1))
              xin = torch.roll(xin, shifts=(dy, dx), dims=(2, 3))
              if rng.random() < 0.5:
                xin = xin.flip(-1)
              with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lo = t(xin.to(memory_format=torch.channels_last))
              loss = F.cross_entropy(lo.float(), y) + 10.0 * col.loss() + 0.10 * _tv_l2(x) + 0.01 * x.square().mean()
              opt.zero_grad(set_to_none=True)
              loss.backward()
              if x.grad is not None:
                x.grad.nan_to_num_(0.0, 0.0, 0.0)
              opt.step()
              with torch.no_grad():
                x.clamp_(lo_b, hi_b)
        xs.append(x.detach().half())
        del x, opt
  return torch.cat(xs, 0)


@torch.no_grad()
def _ensemble_prob_targets(teachers, w_nm, x_pool, bs, temp):
  acc = None
  for t, w in zip(teachers, w_nm):
    t.eval()
    outs = []
    for s in range(0, x_pool.shape[0], bs):
      xb = x_pool[s : s + bs].float().to(memory_format=torch.channels_last)
      with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        outs.append(F.softmax(t(xb).float() / temp, dim=1))
    p = torch.cat(outs, 0) * float(w)
    acc = p if acc is None else acc.add_(p)
  return (acc.clamp_min(1e-7).log() * temp).half()


def _aug(x: torch.Tensor, pad: int, vflip: bool) -> torch.Tensor:
  b, _, h, w = x.shape
  xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
  dy, dx = random.randint(0, 2 * pad), random.randint(0, 2 * pad)
  x = xp[:, :, dy : dy + h, dx : dx + w]
  x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.5, x.flip(-1), x)
  if vflip:
    x = torch.where(torch.rand(b, 1, 1, 1, device=x.device) < 0.5, x.flip(-2), x)
  return x.to(memory_format=torch.channels_last)


def distill_track(
    *,
    track_name: str,
    teachers: list[nn.Module],
    teacher_archs: list[str],
    n_m: np.ndarray,
    g_diag: np.ndarray,
    blood_u8_cpu: torch.Tensor,
    img_sz: int,
    num_classes: int,
    norm_kind: str,
    make_student_fn,
    budget_sec: float,
    seed: int,
    device: torch.device,
) -> nn.Module:
  use_im = norm_kind == "imagenet"
  if img_sz == 200:
    n_ood, s_bs, s_iters, kd_steps, kd_bs, cbs, pad, vflip = 4000, 64, 120, 400, 128, 128, 12, True
    lo_b = torch.tensor((0.0 - IM_MEAN) / IM_STD, device=device).view(1, 3, 1, 1)
    hi_b = torch.tensor((1.0 - IM_MEAN) / IM_STD, device=device).view(1, 3, 1, 1)
  elif img_sz == 64:
    n_ood, s_bs, s_iters, kd_steps, kd_bs, cbs, pad, vflip = 11959, 256, 150, 600, 512, 512, 6, True
    lo_b, hi_b = -4.0, 4.0
  else:
    n_ood, s_bs, s_iters, kd_steps, kd_bs, cbs, pad, vflip = 11959, 512, 160, 1000, 512, 512, 4, False
    lo_b, hi_b = -4.0, 4.0

  temp, lr = 4.0, 1e-3
  w_nm = n_m.astype(np.float64) / float(n_m.sum())
  priors = _client_priors(n_m, g_diag)

  x_b = _make_proxy(blood_u8_cpu, n_ood, img_sz, use_im, seed + 1, device)
  l_b = _ensemble_prob_targets(teachers, w_nm, x_b, cbs, temp)
  x_s = _synthesize(teachers, teacher_archs, priors, img_sz, 6 if img_sz == 200 else 12, s_bs, s_iters, lo_b, hi_b, seed + 20, device)
  l_s = _ensemble_prob_targets(teachers, w_nm, x_s, cbs, temp)

  kd_steps = kd_steps * 2
  student = make_student_fn(pretrained=True, seed=seed)
  opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
  g = torch.Generator(device=device).manual_seed(seed + 55)
  half = kd_bs // 2
  student.train()
  for step in range(kd_steps):
    i1 = torch.randint(0, x_s.shape[0], (half,), generator=g, device=device)
    i2 = torch.randint(0, x_b.shape[0], (kd_bs - half,), generator=g, device=device)
    xb = _aug(torch.cat([x_s[i1].float(), x_b[i2].float()], 0), pad, vflip)
    tb = torch.cat([l_s[i1].float(), l_b[i2].float()], 0)
    _set_cos_lr(opt, step, kd_steps, lr, warmup_frac=0.05, min_ratio=0.02)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
      sl = student(xb)
    tp = F.softmax(tb / temp, dim=1)
    loss = F.kl_div(F.log_softmax(sl.float() / temp, dim=1), tp, reduction="batchmean") * (temp * temp)
    loss.backward()
    opt.step()
  student.eval()
  return student
