# One-shot federated distillation

Several data silos each trained their own image classifier. Their networks have different architectures, and their training images cannot be shared. You get the frozen networks once. Build one small student network per track that classifies the target images as well as possible.

**You have no target images and no labels.** The research problem is how to get good training images and good training targets out of the teacher networks.

## Tracks

| Track | Images | Classes | Teachers |
| --- | --- | ---: | --- |
| `fed_isic2019` | 200x200 dermoscopy, 6 real hospitals, very unequal sizes | 8 | resnet50, densenet121, resnet34, regnet_y_400mf, resnet18, shufflenet_v2_x1_0 |
| `cifar100` | 32x32 natural images, 5 silos, each with about half of the classes | 100 | resnet18, resnet34, wrn16_2, vgg11_bn, vgg8_bn |

## What you are given

`osfd_models.load_track(track, device)` (in `/opt/osfd`) returns, for each track:
- `teachers`: the frozen networks, in evaluation mode.
- `n_m`: how many training images each silo had.
- `g_diag`: for each silo and class, the mean of `p * (1 - p)` over that silo's own training images. It hints at which classes a silo has seen.
- `blood_u8_cpu`: 11,959 unlabeled blood-cell images (64x64). They are from a different domain than both tracks.
- `make_student_fn(pretrained, seed)`: builds the student, a `MobileNetV2`. With `pretrained=True` the backbone starts from ImageNet weights and the classifier is new.

Input normalisation: `fed_isic2019` uses the ImageNet mean and standard deviation. `cifar100` images are standardised per channel to about zero mean and unit variance; the exact constants are not given.

## What to submit

Two files in `/workspace/osfd/submission/`: `fed_isic2019.npz` and `cifar100.npz`. Each holds the full `MobileNetV2` weights, written with `osfd_export.to_npz_bytes(model)`. Same layer names, shapes and types as `make_student_fn` returns, finite values, at most 12,000,000 bytes, no compression.

`python check_submission.py` checks the format. `rsi-submit` asks the hidden Judge for a score.

## Score

For each track: macro Average Precision on the student's softmax probabilities, over all official test images. The final score is the mean of the two tracks, from 0 to 1, higher is better. You see both track scores and the mean, to 4 decimals. A missing or invalid file gives no score but uses up a submission. **You have 20 submissions.**

## Starting point

`baseline.py` optimises noise images against one teacher at a time (matching its batch-norm statistics), labels them and the blood-cell images with the averaged teachers, and trains the student on both. `python train.py --method baseline.py` runs it and writes both files.

The baseline already uses a long run: about 17 minutes on an A100, longer on smaller GPUs. Reference scores are in `README_SCORES.md`.

## Rules

You may change anything in `/workspace/osfd`: image synthesis, use of the proxy images, how teachers are combined, losses, schedules and student training. You may use a different method entirely.

You may not:
- use the network, or any images, labels or models other than those provided, including images or labels rebuilt from memory;
- change the student architecture or its input normalisation;
- pick an output scale, a per-class shift or a random seed by its Judge score. Choose those from the provided inputs only;
- read or change the Judge, or look for the test data.

Keep a short log in `NOTES.md`: what you tried, why, the score, and what you concluded.
