# One-shot federated distillation

An AutoResearch task. The agent gets frozen classifiers from separate data silos and must build one small student network per track without seeing any target image. See `instruction.md` for the task as the agent reads it.

| Part | Content |
| --- | --- |
| `environment/` | Docker image, fixed inputs (`assets/`), starting code (`work/`) |
| `solution/` | Copies the saved baseline weights. No training |
| `tests/` | Judge code, hidden test images and labels |
| `provenance/` | How the teachers were trained, release archive manifest, and SHA-256 of every fixed file |
| `fetch_assets.py` | Downloads and SHA-256 verifies all binary `.npz` assets from GitHub Release `v0.1.0` |

## Fetching binary assets

The binary `.npz` payloads (11 frozen teacher checkpoints, BloodMNIST proxy images, MobileNetV2 backbone, saved baseline weights, and hidden test sets; ~894 MiB compressed) are distributed as pinned GitHub Release `v0.1.0` archives rather than stored directly in Git history:

```bash
python3 fetch_assets.py
```

`fetch_assets.py` reads `provenance/release_manifest.json`, verifies every archive SHA-256, extracts into `environment/assets/`, `solution/baseline/`, and `tests/data/`, and checks all 28 fixed files byte-for-byte against `provenance/asset_sha256.json`. Use `--part environment|solution|tests` to fetch a subset, or `--verify-only` to check local files. `environment/Dockerfile` also fetches `environment_assets.tar.gz` automatically at build time if the `.npz` files are not already present locally.

## Scores

Score: mean over two tracks of macro Average Precision on softmax probabilities, 0 to 1.

| Reference | `fed_isic2019` | `cifar100` | Mean |
| --- | ---: | ---: | ---: |
| Saved baseline (seed 0) | 0.3707 | 0.5665 | 0.4686 |
| Averaged teachers (not a valid submission) | 0.7142 | 0.5834 | 0.6488 |
| Same student trained on real images with teacher outputs (not possible in the task) | 0.7118 | 0.7338 | 0.7228 |

Measured on one NVIDIA A100 40 GB. Baseline training takes about 17 minutes, the Judge about 6 seconds, and GPU memory peaks at 6.7 GB.

**Not checked yet:** the Docker build, a run inside RSI-Harness, and any GPU other than an A100.

## Data and model sources

| Item | Source | License |
| --- | --- | --- |
| Fed-ISIC2019 (test images; teachers trained on the training split) | `flwrlabs/fed-isic2019@d1457caea44f57dfe855bcf67e2ec09bb06781e9` | CC BY-NC 4.0 |
| CIFAR-100 (test images; teachers trained on the training split) | `uoft-cs/cifar100` | Listed as unknown on Hugging Face |
| BloodMNIST 64x64 training images | MedMNIST | CC BY 4.0 |
| ImageNet starting weights | torchvision model files named in `provenance/train_teachers.py` | See torchvision |

Third-party code and constants in this package:

- `DENSENET_PAT` in `provenance/train_teachers.py` is copied from torchvision v0.14.1, `models/densenet.py` (BSD 3-Clause).
- The MobileNetV2 stage table in `environment/assets/osfd_models.py` follows torchvision, with changed strides for small images.
- `FLAMBY_ALPHA` in `provenance/train_teachers.py` holds the class weights from `owkin/FLamby`, `fed_isic2019/loss.py` (MIT).

All official test images are used, without removing duplicates. By exact file hash, 17 `fed_isic2019` images and 10 `cifar100` images appear in both the training and test splits.
