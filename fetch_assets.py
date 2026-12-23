#!/usr/bin/env python3
"""Download and SHA-256 verify binary assets from the pinned GitHub Release.

Usage:
  python3 fetch_assets.py                  # download and verify all parts
  python3 fetch_assets.py --part environment
  python3 fetch_assets.py --verify-only    # verify local files without downloading
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tarfile
import tempfile
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
RELEASE_MANIFEST = ROOT / "provenance" / "release_manifest.json"
ASSET_SHA256 = ROOT / "provenance" / "asset_sha256.json"


def sha256_file(path: pathlib.Path) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def verify_files(root: pathlib.Path, rel_paths: list[str], expected_map: dict[str, str]) -> list[str]:
  problems: list[str] = []
  for rel in rel_paths:
    p = root / rel
    if not p.is_file():
      problems.append(f"missing: {rel}")
      continue
    got = sha256_file(p)
    exp = expected_map[rel]
    if got != exp:
      problems.append(f"sha256 mismatch: {rel} (got {got}, expected {exp})")
  return problems


def download_and_verify(url: str, dest: pathlib.Path, expected_sha256: str) -> None:
  req = urllib.request.Request(url, headers={"User-Agent": "oneshot-fed-distill-fetch/0.1.0"})
  h = hashlib.sha256()
  total = 0
  with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as out:
    while True:
      chunk = resp.read(1 << 20)
      if not chunk:
        break
      out.write(chunk)
      h.update(chunk)
      total += len(chunk)
  got = h.hexdigest()
  if got != expected_sha256:
    raise RuntimeError(f"Archive SHA-256 mismatch for {url}: got {got}, expected {expected_sha256}")
  print(f"  verified archive ({total / (1024 * 1024):.2f} MiB, sha256={got[:12]}...)", flush=True)


def safe_extract_tar_gz(archive: pathlib.Path, target_dir: pathlib.Path) -> None:
  target_dir.mkdir(parents=True, exist_ok=True)
  base = target_dir.resolve()
  with tarfile.open(archive, mode="r:gz") as tf:
    members = tf.getmembers()
    for m in members:
      if not m.isfile():
        raise RuntimeError(f"Refusing non-regular tar member: {m.name}")
      rel = pathlib.PurePosixPath(m.name)
      if rel.is_absolute() or ".." in rel.parts:
        raise RuntimeError(f"Refusing unsafe tar path: {m.name}")
      dest = (base / pathlib.Path(*rel.parts)).resolve()
      if base != dest and base not in dest.parents:
        raise RuntimeError(f"Refusing path outside target dir: {m.name}")
    for m in members:
      dest = base / pathlib.Path(*pathlib.PurePosixPath(m.name).parts)
      dest.parent.mkdir(parents=True, exist_ok=True)
      src = tf.extractfile(m)
      assert src is not None
      with src, open(dest, "wb") as out:
        while True:
          chunk = src.read(1 << 20)
          if not chunk:
            break
          out.write(chunk)


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument(
      "--part",
      choices=("all", "environment", "solution", "tests"),
      default="all",
      help="Which asset bundle(s) to fetch or verify.",
  )
  ap.add_argument("--root", type=pathlib.Path, default=ROOT, help="Repository root directory.")
  ap.add_argument("--verify-only", action="store_true", help="Only verify existing local files.")
  ap.add_argument("--force", action="store_true", help="Re-download even if local files match.")
  args = ap.parse_args()

  manifest = json.loads(RELEASE_MANIFEST.read_text())
  expected_map = json.loads(ASSET_SHA256.read_text())
  parts = list(manifest["archives"]) if args.part == "all" else [args.part]

  all_problems: list[str] = []
  for part in parts:
    spec = manifest["archives"][part]
    existing_problems = verify_files(args.root, spec["files"], expected_map)
    if args.verify_only:
      all_problems.extend(existing_problems)
      if not existing_problems:
        print(f"[{part}] ok ({len(spec['files'])} files verified)")
      continue

    if not existing_problems and not args.force:
      print(f"[{part}] already present and verified ({len(spec['files'])} files); skipping download")
      continue

    url = f"{manifest['base_url']}/{spec['filename']}"
    print(f"[{part}] downloading {url} ...", flush=True)
    with tempfile.TemporaryDirectory() as td:
      archive = pathlib.Path(td) / spec["filename"]
      download_and_verify(url, archive, spec["sha256"])
      safe_extract_tar_gz(archive, args.root / spec["target_dir"])

    post_problems = verify_files(args.root, spec["files"], expected_map)
    if post_problems:
      all_problems.extend(post_problems)
    else:
      print(f"[{part}] extracted and verified {len(spec['files'])} files", flush=True)

  if args.part == "all":
    tracked_fixed = [k for k in expected_map if not k.endswith(".npz")]
    all_problems.extend(verify_files(args.root, tracked_fixed, expected_map))

  if all_problems:
    print("VERIFICATION FAILED:", file=sys.stderr)
    for item in all_problems:
      print(f"  - {item}", file=sys.stderr)
    return 1

  print("All selected assets verified successfully.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
