"""Checks that both submission files have the right format. It cannot score them."""
import pathlib
import sys
import zipfile

import numpy as np

sys.path.insert(0, "/opt/osfd")
import osfd_models  # noqa: E402

ok = True
for track in ("fed_isic2019", "cifar100"):
  f = pathlib.Path(__file__).resolve().parent / "submission" / f"{track}.npz"
  s = osfd_models.track_spec(track)
  ref = osfd_models.make_student(s["num_classes"], s["img_sz"]).state_dict()
  try:
    if f.stat().st_size > 12_000_000:
      raise ValueError("file is larger than 12,000,000 bytes")
    if any(i.compress_type != zipfile.ZIP_STORED for i in zipfile.ZipFile(f).infolist()):
      raise ValueError("file must not be compressed; use osfd_export.to_npz_bytes")
    with np.load(f, allow_pickle=False) as z:
      if set(z.files) != set(ref):
        raise ValueError("weight names do not match the student")
      for k, v in ref.items():
        if z[k].shape != tuple(v.shape) or z[k].dtype != v.numpy().dtype:
          raise ValueError(f"wrong shape or type: {k}")
        if not np.isfinite(z[k]).all():
          raise ValueError(f"not finite: {k}")
    print(f"{track}: format ok")
  except Exception as e:
    ok = False
    print(f"{track}: NOT ok: {e}")
sys.exit(0 if ok else 1)
