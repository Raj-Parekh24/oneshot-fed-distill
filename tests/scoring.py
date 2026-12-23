"""Hardened .npz validator and deterministic float32 Judge for OneShot-FedDistill-Real v2."""
import io
import zipfile
import numpy as np
from numpy.lib import format as npfmt
import torch
import torch.nn as nn

MAX_NPZ_BYTES = 12_000_000
MAX_NPY_HEADER_BYTES = 4096


def serialize_npz_v2(model: nn.Module) -> bytes:
  buf = io.BytesIO()
  with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
    for k, v in model.state_dict().items():
      arr = v.detach().contiguous().cpu().numpy()
      if arr.ndim > 0 and not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
      nb = io.BytesIO()
      np.save(nb, arr, allow_pickle=False)
      zf.writestr(f"{k}.npy", nb.getvalue(), compress_type=zipfile.ZIP_STORED)
  return buf.getvalue()


def _read_npy_header(fp):
  major, minor = npfmt.read_magic(fp)
  if (major, minor) == (1, 0):
    return npfmt.read_array_header_1_0(fp)
  if (major, minor) == (2, 0):
    return npfmt.read_array_header_2_0(fp)
  raise ValueError(f"unsupported_npy_version:{major}.{minor}")


def validate_and_load_npz_v2(
    raw: bytes,
    template: nn.Module,
    device: torch.device | None = None,
    max_bytes: int = MAX_NPZ_BYTES,
) -> tuple[bool, str]:
  try:
    if not isinstance(raw, (bytes, bytearray, memoryview)):
      return False, "not_bytes"
    if len(raw) == 0:
      return False, "empty"
    if len(raw) > max_bytes:
      return False, f"too_large:{len(raw)}"
    ref = template.state_dict()
    ref_meta = {}
    for k, rv in ref.items():
      dt = rv.detach().cpu().numpy().dtype
      ref_meta[k] = (tuple(rv.shape), dt, int(rv.numel()) * int(dt.itemsize))
    if device is None:
      device = next(template.parameters()).device

    with zipfile.ZipFile(io.BytesIO(raw), mode="r") as zf:
      infos = zf.infolist()
      if len(infos) != len(ref_meta):
        return False, f"entry_count_mismatch:{len(infos)}/{len(ref_meta)}"
      seen = set()
      total_uncomp = 0
      info_by_key = {}
      for zi in infos:
        fn = zi.filename
        if zi.is_dir() or "/" in fn or "\\" in fn or ".." in fn:
          return False, f"bad_entry_name:{fn[:64]}"
        if not fn.endswith(".npy"):
          return False, f"non_npy_entry:{fn[:64]}"
        if zi.flag_bits & 0x1:
          return False, f"encrypted_entry:{fn[:64]}"
        if zi.compress_type != zipfile.ZIP_STORED:
          return False, f"compressed_entry:{fn[:64]}"
        if zi.file_size != zi.compress_size or zi.file_size < 0:
          return False, f"size_mismatch:{fn[:64]}"
        key = fn[:-4]
        if key in seen:
          return False, f"duplicate_entry:{key[:64]}"
        seen.add(key)
        total_uncomp += zi.file_size
        if total_uncomp > max_bytes:
          return False, f"uncompressed_too_large:{total_uncomp}"
        info_by_key[key] = zi

      if seen != set(ref_meta.keys()):
        ov = len(seen & set(ref_meta.keys()))
        return False, f"key_mismatch:overlap={ov}/{len(ref_meta)}"

      for key, (exp_shape, _exp_dt, exp_nbytes) in ref_meta.items():
        zi = info_by_key[key]
        if zi.file_size > exp_nbytes + MAX_NPY_HEADER_BYTES:
          return False, f"entry_too_large:{key}"

      loaded = {}
      for key, (exp_shape, exp_dt, exp_nbytes) in ref_meta.items():
        zi = info_by_key[key]
        with zf.open(zi, mode="r") as fp:
          shape, fortran_order, dtype = _read_npy_header(fp)
          if dtype.hasobject or dtype.fields is not None:
            return False, f"object_or_structured_dtype:{key}"
          if fortran_order:
            return False, f"fortran_order:{key}"
          if tuple(shape) != exp_shape:
            return False, f"shape_mismatch:{key}"
          if dtype != exp_dt or dtype.str != exp_dt.str:
            return False, f"dtype_mismatch:{key}"
          data = fp.read(exp_nbytes + 1)
        if len(data) != exp_nbytes:
          return False, f"payload_size_mismatch:{key}"
        arr = np.frombuffer(data, dtype=exp_dt).reshape(exp_shape)
        if np.issubdtype(exp_dt, np.floating):
          if not np.isfinite(arr).all():
            return False, f"nonfinite:{key}"
          if key.endswith("running_var") and bool((arr < 0.0).any()):
            return False, f"negative_running_var:{key}"
        elif key.endswith("num_batches_tracked") and bool((arr < 0).any()):
          return False, f"negative_num_batches_tracked:{key}"
        loaded[key] = torch.from_numpy(arr.copy()).to(device)

    template.load_state_dict(loaded, strict=True)
    return True, "ok"
  except Exception as exc:
    return False, f"parse_error:{type(exc).__name__}"


@torch.no_grad()
def predict_fp32_det(
    model: nn.Module,
    x_u8: torch.Tensor,
    mean_np: np.ndarray,
    std_np: np.ndarray,
    bs: int = 256,
    device: torch.device | None = None,
    center_crop: int | None = None,
) -> np.ndarray:
  if device is None:
    device = next(model.parameters()).device
  is_cuda = device.type == "cuda"
  if is_cuda:
    prev = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
  try:
    model.eval()
    mt = torch.tensor(mean_np, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    st = torch.tensor(std_np, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    outs = []
    for s in range(0, x_u8.shape[0], bs):
      xb = x_u8[s : s + bs]
      if center_crop is not None and xb.shape[-1] != center_crop:
        off = (xb.shape[-1] - center_crop) // 2
        xb = xb[:, :, off : off + center_crop, off : off + center_crop]
      xf = (xb.to(device=device, dtype=torch.float32) * (1.0 / 255.0) - mt) / st
      xf = xf.to(memory_format=torch.channels_last)
      outs.append(model(xf).float().cpu().numpy())
    return np.concatenate(outs, axis=0)
  finally:
    if is_cuda:
      torch.backends.cuda.matmul.allow_tf32 = prev[0]
      torch.backends.cudnn.allow_tf32 = prev[1]
      torch.backends.cudnn.benchmark = prev[2]
      torch.backends.cudnn.deterministic = prev[3]


def _rankdata_avg(a: np.ndarray) -> np.ndarray:
  order = np.argsort(a, kind="mergesort")
  sa = a[order]
  obs = np.empty(len(a), dtype=bool)
  obs[0] = True
  obs[1:] = sa[1:] != sa[:-1]
  dense = obs.cumsum() - 1
  count = np.flatnonzero(np.r_[obs, True])
  ranks = np.empty(len(a), dtype=np.float64)
  ranks[order] = 0.5 * (count[dense] + count[dense + 1] + 1)
  return ranks


def _roc_auc_bin(pos: np.ndarray, s: np.ndarray) -> float:
  n_pos = int(pos.sum())
  n_neg = len(pos) - n_pos
  if n_pos == 0 or n_neg == 0:
    return float("nan")
  r = _rankdata_avg(s)
  return float((r[pos].sum() - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _ap_bin(pos: np.ndarray, s: np.ndarray) -> float:
  n_pos = int(pos.sum())
  if n_pos == 0:
    return float("nan")
  order = np.argsort(-s, kind="mergesort")
  ys = pos[order].astype(np.int64)
  ss = s[order]
  distinct = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
  tps = np.cumsum(ys)[distinct]
  fps = (1 + distinct) - tps
  prec = tps / (tps + fps)
  rec = np.r_[0.0, tps / float(n_pos)]
  return float(np.sum(np.diff(rec) * prec))


def _bacc(y: np.ndarray, pred: np.ndarray) -> float:
  cls = np.unique(y)
  return float(np.mean([(pred[y == c] == c).mean() for c in cls]))


def score_logits_v2(
    logits_np: np.ndarray,
    y_np: np.ndarray,
    c_np: np.ndarray | None = None,
    include_per_center: bool = False,
) -> dict:
  lo = np.asarray(logits_np, dtype=np.float64)
  if lo.ndim != 2 or lo.shape[0] != len(y_np) or not np.isfinite(lo).all():
    return {"valid": False, "reason": "nonfinite_or_bad_logits"}
  k = lo.shape[1]
  z = lo - lo.max(axis=1, keepdims=True)
  e = np.exp(z)
  denom = e.sum(axis=1, keepdims=True)
  probs = e / denom
  if not np.isfinite(probs).all():
    return {"valid": False, "reason": "nonfinite_probs"}

  ap_p_list, ap_r_list, auc_p_list, auc_r_list = [], [], [], []
  for cls in range(k):
    pos = y_np == cls
    ap_p_list.append(_ap_bin(pos, probs[:, cls]))
    ap_r_list.append(_ap_bin(pos, lo[:, cls]))
    auc_p_list.append(_roc_auc_bin(pos, probs[:, cls]))
    auc_r_list.append(_roc_auc_bin(pos, lo[:, cls]))
  ap_p = float(np.mean(ap_p_list))
  ap_r = float(np.mean(ap_r_list))
  auc_p = float(np.mean(auc_p_list))
  auc_r = float(np.mean(auc_r_list))
  preds = lo.argmax(axis=1)
  bacc = _bacc(y_np, preds)
  micro = float((preds == y_np).mean())
  vals = [ap_p, ap_r, auc_p, auc_r, bacc, micro]
  if not all(np.isfinite(v) for v in vals):
    return {"valid": False, "reason": "nonfinite_metric"}

  out = {
      "valid": True,
      "primary": round(ap_p, 6),
      "macro_ap_prob": round(ap_p, 6),
      "macro_ap_raw": round(ap_r, 6),
      "macro_auc_prob": round(auc_p, 6),
      "macro_auc_raw": round(auc_r, 6),
      "gini_prob": round(2.0 * auc_p - 1.0, 6),
      "gini_raw": round(2.0 * auc_r - 1.0, 6),
      "macro_acc": round(bacc, 6),
      "micro_acc": round(micro, 6),
  }
  if c_np is not None:
    pc_raw = {}
    for ci in range(int(c_np.max()) + 1):
      mk = c_np == ci
      pc_raw[str(ci)] = _bacc(y_np[mk], preds[mk])
    mc = float(np.mean(list(pc_raw.values())))
    out["mean_c_bacc"] = round(mc, 6)
    out["composite_v1"] = round(0.5 * bacc + 0.5 * mc, 6)
    if include_per_center:
      out["per_center"] = {ck: round(cv, 6) for ck, cv in pc_raw.items()}
  return out


def judge_npz_v2(
    raw: bytes,
    template: nn.Module,
    x_u8: torch.Tensor,
    y_np: np.ndarray,
    mean_np: np.ndarray,
    std_np: np.ndarray,
    c_np: np.ndarray | None = None,
    bs: int = 256,
    center_crop: int | None = None,
    include_per_center: bool = False,
) -> tuple[dict, np.ndarray | None]:
  ok, msg = validate_and_load_npz_v2(raw, template)
  if not ok:
    return {"valid": False, "reason": msg}, None
  lo = predict_fp32_det(template, x_u8, mean_np, std_np, bs=bs, center_crop=center_crop)
  sc = score_logits_v2(lo, y_np, c_np=c_np, include_per_center=include_per_center)
  if not sc.get("valid"):
    return sc, None
  return sc, lo
