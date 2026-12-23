"""Writes a student in the only format the Judge accepts."""
import io
import zipfile

import numpy as np
import torch.nn as nn


def to_npz_bytes(model: nn.Module) -> bytes:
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
