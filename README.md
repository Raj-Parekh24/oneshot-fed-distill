# One-Shot Federated Distillation Across Mismatched Networks

A benchmark and reference implementation for **data-free, one-shot federated knowledge distillation** across heterogeneous client architectures.

In this setting, separate data silos each train their own image classifier locally and share their frozen model weights **once**—never their training images. Because each silo uses a different network architecture, standard parameter averaging (e.g., FedAvg) does not apply. The goal is to distill the combined knowledge of the frozen heterogeneous teachers into a single compact `MobileNetV2` student per track, using only:

- the frozen teacher checkpoints,
- per-silo sample counts (`n_m`) and a single per-silo, per-class uncertainty statistic (`g_diag`),
- an unrelated unlabeled proxy image pool (BloodMNIST 64×64), and
- an ImageNet-pretrained `MobileNetV2` backbone (without classifier head).

No target-domain images or labels are provided for distillation.

---

## Tracks

| Track | Image Domain & Size | Classes | Silos / Partitioning | Teacher Architectures |
| --- | --- | ---: | --- | --- |
| `fed_isic2019` | 200×200 dermoscopy | 8 | 6 real hospitals (unequal sizes: 9,930; 3,163; 2,691; 1,807; 655; 351) | `resnet50`, `densenet121`, `resnet34`, `regnet_y_400mf`, `resnet18`, `shufflenet_v2_x1_0` |
| `cifar100` | 32×32 natural images | 100 | 5 Dirichlet($\alpha = 0.1$) silos (sizes: 10,833; 6,762; 10,580; 9,276; 12,549; each sees ~half of the classes) | `resnet18`, `resnet34`, `wrn16_2`, `vgg11_bn`, `vgg8_bn` |

**Input normalization:**
- `fed_isic2019` inputs use standard ImageNet channel mean/std (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`).
- `cifar100` inputs are standardized per channel to approximately zero mean and unit variance (exact dataset mean/std are intentionally withheld from the distillation environment).

---

## Repository Structure

```text
oneshot-fed-distill/
├── README.md
├── LICENSE                          # Apache-2.0 (see third-party notices below)
├── fetch_assets.py                  # Downloads & SHA-256 verifies binary assets from Release v0.1.0
├── instruction.md                   # Concise problem specification and rules
├── task.toml                        # Container/resource metadata
├── environment/
│   ├── Dockerfile                   # Reproducible PyTorch 2.5.1 + CUDA 12.4 image
│   ├── assets/
│   │   ├── osfd_models.py           # Teacher/student architectures and load_track() API
│   │   ├── osfd_export.py           # Uncompressed .npz student exporter (to_npz_bytes)
│   │   └── tracks.json              # Track specs, n_m, and g_diag statistics
│   └── work/
│       ├── baseline.py              # Starting data-free distillation baseline
│       ├── train.py                 # CLI runner for any method exposing distill_track()
│       ├── check_submission.py      # Offline format validator for submission/*.npz
│       └── README_SCORES.md         # Baseline reference scores
├── solution/
│   └── solve.sh                     # Copies precomputed baseline weights into submission/
├── tests/
│   ├── judge.py                     # Deterministic float32 evaluator on held-out test splits
│   ├── scoring.py                   # Hardened .npz loader and macro-AP/AUC/accuracy metrics
│   └── test.sh                      # Entrypoint executing tests/judge.py
└── provenance/
    ├── train_teachers.py            # Reference script documenting how teachers were trained
    ├── asset_sha256.json            # Byte-for-byte SHA-256 checksums for all 28 fixed files
    └── release_manifest.json        # Release archive URLs, byte sizes, and SHA-256 checksums
```

---

## Fetching Binary Assets

The binary `.npz` payloads—11 frozen teacher checkpoints, 11,959 unlabeled BloodMNIST proxy images, the `MobileNetV2` backbone, saved baseline student checkpoints, and test splits (~894 MiB compressed)—are hosted as pinned archives in [GitHub Release `v0.1.0`](https://github.com/Raj-Parekh24/oneshot-fed-distill/releases/tag/v0.1.0) rather than stored in Git history.

Fetch and verify all assets:

```bash
python3 fetch_assets.py
```

Useful options:
- `python3 fetch_assets.py --part environment` — download only `environment/assets/` (teachers, proxy data, backbone)
- `python3 fetch_assets.py --part solution` — download only `solution/baseline/` (saved baseline student `.npz` files)
- `python3 fetch_assets.py --part tests` — download only `tests/data/` (evaluation test sets)
- `python3 fetch_assets.py --verify-only` — verify existing local files against `provenance/asset_sha256.json` without downloading

`fetch_assets.py` uses only the Python standard library, verifies every downloaded archive against `provenance/release_manifest.json`, performs safe extraction, and verifies all 28 fixed files byte-for-byte against `provenance/asset_sha256.json`.

---

## Provided API & Inputs

`osfd_models.load_track(track, device)` returns a dictionary with all inputs for a track:

| Key | Description |
| --- | --- |
| `track_name` | `"fed_isic2019"` or `"cifar100"` |
| `teachers` | List of frozen `nn.Module` teachers in `eval()` mode (`requires_grad=False`) |
| `teacher_archs` | Architecture name per teacher |
| `n_m` | `int64` array of per-silo training sample counts |
| `g_diag` | `float64` array of shape `(M, C)`: mean of $p_c(1 - p_c)$ over each silo's local training set, signaling which classes a silo has seen |
| `blood_u8_cpu` | `uint8` tensor of 11,959 unlabeled 64×64 BloodMNIST images on CPU |
| `img_sz` | Spatial input size (`200` for `fed_isic2019`, `32` for `cifar100`) |
| `num_classes` | Number of classes (`8` or `100`) |
| `norm_kind` | `"imagenet"` or `"standardized"` |
| `make_student_fn(pretrained=True, seed=0)` | Instantiates the fixed `MobileNetV2` student (ImageNet backbone when `pretrained=True`, freshly initialized classifier head) |

Custom methods implement the signature:

```python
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
    ...
```

---

## Baseline Method (`environment/work/baseline.py`)

The reference baseline combines single-teacher batch-norm inversion with cross-domain proxy distillation:

1. **Client class prior estimation (`_client_priors`):** Combines normalized `g_diag` with $n_m$-weighted class shares to sample target class labels per teacher.
2. **Per-teacher model inversion (`_synthesize`):** Initializes synthetic batches from 1/f pink noise (`_make_pink`) and optimizes them against one teacher at a time in two coarse-to-fine resolution stages (half resolution $\to$ full resolution) using cross-entropy, Huber-weighted BatchNorm running mean/log-variance matching (`_BNStatsHook`), L2 total variation (`_tv_l2`), L2 image regularization, random spatial shifts, and horizontal flips (6 rounds for `fed_isic2019`, 12 rounds for `cifar100`).
3. **Cross-domain proxy pool (`_make_proxy`):** Resizes and normalizes unlabeled BloodMNIST images to the track resolution (`4,000` images for `fed_isic2019`, all `11,959` for `cifar100`).
4. **Ensemble soft labeling (`_ensemble_prob_targets`):** Labels both synthetic and proxy images using $n_m$-weighted averaged teacher softmax probabilities at temperature $T = 4.0$.
5. **Student distillation:** Trains an ImageNet-initialized `MobileNetV2` with `AdamW` and cosine LR decay on 50/50 synthetic + proxy mini-batches using temperature-scaled KL divergence (`800` steps for `fed_isic2019`, `2,000` steps for `cifar100`).

---

## Usage

### 1. Run Training & Export Student Weights

Set `OSFD_ASSETS` if running outside Docker (inside Docker, `/opt/osfd` is preconfigured):

```bash
python3 fetch_assets.py
export PYTHONPATH="$PWD/environment/assets:${PYTHONPATH:-}"
export OSFD_ASSETS="$PWD/environment/assets"

python3 environment/work/train.py \
  --method environment/work/baseline.py \
  --tracks fed_isic2019,cifar100 \
  --seed 0
```

This writes uncompressed `.npz` weight files via `osfd_export.to_npz_bytes(model)` to `environment/work/submission/fed_isic2019.npz` and `environment/work/submission/cifar100.npz`.

### 2. Validate Submission Format

```bash
python3 environment/work/check_submission.py
```

Checks file size ($\le 12{,}000{,}000$ bytes), uncompressed ZIP storage (`ZIP_STORED`), exact state-dict key/shape/dtype match against `MobileNetV2`, and finiteness of all tensors.

### 3. Evaluate on Held-Out Test Splits

```bash
OSFD_SUBMISSION="$PWD/environment/work/submission" \
OSFD_REWARD="/tmp/reward.json" \
python3 tests/judge.py
```

`tests/judge.py` loads only the raw `.npz` weight files (executing no submitted code), validates them strictly via `tests/scoring.py` (`validate_and_load_npz_v2`), runs deterministic `float32` inference (TF32 disabled, cuDNN deterministic) over all official test images (4,650 for `fed_isic2019`, 10,000 for `cifar100`), and computes **macro Average Precision** on softmax probabilities per track and their unweighted mean.

### 4. Docker Build

```bash
docker build -t osfd:v0.1.0 environment/
```

`environment/Dockerfile` uses `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel` (pinned by digest). If `environment/assets/*.npz` files are not present locally when building, the `Dockerfile` automatically downloads and SHA-256 verifies `environment_assets.tar.gz` from Release `v0.1.0` during the image build and marks `/opt/osfd` read-only.

---

## Reference Scores

Metric: macro Average Precision on softmax probabilities (one-vs-rest), averaged across both tracks (range 0 to 1, higher is better).

| Reference | `fed_isic2019` | `cifar100` | Mean |
| --- | ---: | ---: | ---: |
| Saved baseline (`baseline.py`, seed 0) | 0.3707 | 0.5665 | 0.4686 |
| Same baseline method, two earlier runs (average) | 0.3753 | 0.5658 | 0.4705 |
| Averaged teachers (reference ceiling; multi-model ensemble) | 0.7142 | 0.5834 | 0.6488 |
| Same `MobileNetV2` student trained on real images with teacher soft targets (oracle upper bound) | 0.7118 | 0.7338 | 0.7228 |

Measured on a single NVIDIA A100 40 GB GPU:
- Baseline training (`baseline.py`, both tracks): ~17 minutes; peak GPU memory 6.7 GB.
- Evaluation (`tests/judge.py`, both tracks): ~6 seconds.
- Baseline run-to-run standard deviation (6 normal-length runs): ~0.0075 (`fed_isic2019`), ~0.0024 (`cifar100`).

*Note: Docker image execution and GPUs other than NVIDIA A100 have not been benchmarked yet.*

---

## Teacher Provenance

`provenance/train_teachers.py` documents the exact training procedure used to generate the 11 frozen teachers:

- **`fed_isic2019`:** 6 ImageNet-pretrained `torchvision` backbones trained per hospital silo on the `FLamby` Fed-ISIC2019 split using focal loss with `FLAMBY_ALPHA` class weights and affine/color augmentations (`Adam`, cosine LR, 18–22 epochs).
- **`cifar100`:** 5 small-image architectures trained from scratch on a seeded Dirichlet($\alpha = 0.1$) 5-client partition (`SGD` with Nesterov momentum 0.9, weight decay $5 \times 10^{-4}$, cosine LR, 60 epochs).
- **`g_diag`:** Computed per silo on its own training split as the mean of $p \cdot (1 - p)$ across classes.

---

## Data, Model Sources, and Licenses

Code in this repository is licensed under the **Apache License 2.0** (see `LICENSE`), subject to the third-party notices and dataset licenses below.

| Item | Source | License |
| --- | --- | --- |
| Fed-ISIC2019 (hospital split & test images) | `flwrlabs/fed-isic2019@d1457caea44f57dfe855bcf67e2ec09bb06781e9` | CC BY-NC 4.0 |
| CIFAR-100 (train/test splits) | `uoft-cs/cifar100` | Listed as unknown on Hugging Face |
| BloodMNIST 64×64 training images | MedMNIST | CC BY 4.0 |
| ImageNet pretrained backbones | `torchvision` model weights listed in `provenance/train_teachers.py` | See `torchvision` |

Third-party code and constants:
- `DENSENET_PAT` in `provenance/train_teachers.py` is adapted from `torchvision` v0.14.1 (`models/densenet.py`, BSD 3-Clause).
- The `MobileNetV2` inverted-residual stage table in `environment/assets/osfd_models.py` follows `torchvision`, with adjusted strides for small images.
- `FLAMBY_ALPHA` in `provenance/train_teachers.py` uses class weights from `owkin/FLamby` (`fed_isic2019/loss.py`, MIT).

All official test images are used without deduplication. By exact file hash, 17 `fed_isic2019` images and 10 `cifar100` images appear in both the official training and test splits.
