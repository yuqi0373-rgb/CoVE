# C3-SP

Few-shot fine-grained image classification with conditional response calibration and peak-conditioned evidence readout. The complete model uses a ResNet-12 backbone and three feature branches. Calibration and consensus/context pooling are applied to the middle and deep branches.

## Installation

Python 3.10 or newer is recommended. Install a matching PyTorch/torchvision build for your CPU or CUDA device, then install the dependencies:

```bash
pip install -r requirements.txt
```

The code is self-contained. Datasets are downloaded separately. Place the released inference weights in `../C3-SP-weights/`, alongside this source folder.

## Data

Download the datasets from the following sources. The Cars/Dogs links are the prepared archives distributed by the [Bi-FRN authors](https://github.com/PRIS-CV/Bi-FRN#dataset), matching the sources used for the released weights.

| Dataset | Download | Dataset/source page |
|---|---|---|
| CUB-200-2011 | [Images and annotations](https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz) | [Caltech](https://www.vision.caltech.edu/datasets/cub_200_2011/) |
| Flowers102 | [Images](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz), [image labels](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat) | [Oxford VGG](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) |
| Stanford Cars | [Prepared Cars archive](https://drive.google.com/file/d/1ImEPQH5gHpSE_Mlq8bRvxxcUXOwdHIeF/view) | [Bi-FRN data instructions](https://github.com/PRIS-CV/Bi-FRN#dataset) |
| Stanford Dogs | [Prepared Dogs archive](https://drive.google.com/file/d/13avzK22oatJmtuyK0LlShWli00NsF6N0/view) | [Stanford dataset page](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html), [Bi-FRN data instructions](https://github.com/PRIS-CV/Bi-FRN#dataset) |

Extract the Cars/Dogs archives and use their class folders under `train/` and `test/`. For CUB, select the original `images/<class>/` folders using the lists in `splits/cub_raw.json`; use uncropped RGB images. For Flowers, group `jpg/image_*.jpg` by the one-based labels in `imagelabels.mat`, name the folders `class_001` through `class_102`, and select the training/test classes using `splits/flower.json`. This is a class-disjoint few-shot split; Oxford's within-class `setid.mat` split is not used. Include every image belonging to each selected class. Folder names must exactly match the supplied lists.

Use the class-folder names listed in `splits/<dataset>.json`:

```text
data/flower/
  train/
    class_001/image.jpg
    ...
  test/
    class_013/image.jpg
    ...
```

| Dataset argument | Training classes | Test classes | Many-way |
|---|---:|---:|---:|
| `cub_raw` | 100 | 50 | 50 |
| `flower` | 51 | 25 | 25 |
| `stanford_car` | 130 | 49 | 49 |
| `stanford_dog` | 70 | 30 | 30 |

CUB uses uncropped images. Flowers uses the explicit class lists included in this repository. Keep original image filenames and the same image inventory when evaluating a saved episode bank.

Training applies random resized cropping to 84×84, color jitter of 0.4, random horizontal flipping, and ImageNet mean/std normalization. Testing resizes the shorter edge to 92, takes one 84×84 center crop, and applies the same normalization.

To cache deterministic test crops:

```bash
python prepare_data.py --dataset flower --data-root data/flower
```

Evaluation automatically uses `test_pre/` when present. These PNGs are already cropped; only normalization is applied to them.

## Training

```bash
python train.py --dataset flower --data-root data/flower --output runs/flower
```

The entry point runs the requested epoch budget: 800 epochs by default, with 10-way 5-shot episodes and 15 query images per class. Each update uses 200 images. Training uses SGD with learning rate 0.1, momentum 0.9, Nesterov momentum, weight decay 0.0005, and a learning-rate multiplier of 0.1 after epoch 400. It reads the training split only and saves the final model as `model.pt`.

Dataset defaults are in `configs/`. The default numbers of updates per epoch are 27, 19, 48, and 56 for CUB, Flowers, Cars, and Dogs. The three episodic Intra-Inter losses and global training-class loss have equal weights. CUB/Flowers use BF16 autocast on CUDA with FP32-sensitive calibration/readout operations; Cars/Dogs and CPU training use FP32. Initialization, sampling, and augmentation use seed 42 by default. CUDA adaptive-max-pooling backward is not guaranteed to be bitwise reproducible, including when resuming a run.

`last.pt` contains the model, optimizer, scheduler, random states, counters, and completed epoch for resume. Resume checkpoints must come from this trainer:

```bash
python train.py --dataset flower --data-root data/flower --output runs/flower \
  --resume runs/flower/last.pt
```

Use an empty output directory for a fresh run. `--epochs`, `--episodes-per-epoch`, `--lr`, `--weight-decay`, `--seed`, and `--workers` configure the training run. Evaluation is a separate entry point using an explicitly chosen checkpoint.

## Evaluation

```bash
python evaluate.py --dataset flower --data-root data/flower \
  --checkpoint ../C3-SP-weights/flower/c3sp_5w1s.pt \
  --way 5 --shot 1 --output runs/flower_5w1s

python evaluate.py --dataset flower --data-root data/flower \
  --checkpoint ../C3-SP-weights/flower/c3sp_25w1s.pt \
  --way 25 --shot 5 --output runs/flower_25w5s
```

Defaults are 2000 episodes, 16 query images per class, and seed 42. Each branch averages support descriptors to form class prototypes. Query and prototype vectors are normalized, and the three cosine scores are summed. Evaluation uses FP32 and fixed model parameters.

`results.json` contains mean query accuracy and the episode-level 95% confidence interval. `episodes.npz` contains image indices, relative image paths, predictions, and per-episode accuracies. To evaluate exactly the same episodes again:

```bash
python evaluate.py --dataset flower --data-root data/flower \
  --checkpoint ../C3-SP-weights/flower/c3sp_5w1s.pt --way 5 --shot 1 \
  --tasks runs/flower_5w1s/episodes.npz --output runs/flower_5w1s_repeat
```

An existing NPZ bank with keys such as `5w1s` or `25w5s` is also accepted. Its indices must refer to the exact sorted `ImageFolder` inventory for the current test split. Class ordering, support/query membership, and within-episode uniqueness are checked.

## One query

Place the support images in class folders with equal image counts:

```text
support/
  class_a/image.jpg
  class_b/image.jpg
```

```bash
python predict.py --dataset flower --checkpoint /path/to/model.pt \
  --support support --query query.jpg --output prediction.json
```

For images already processed into the 84×84 test crop, add `--preprocessed`. Output values are summed cosine scores, rather than calibrated probabilities.

```python
import torch
from c3sp import load_model, cosine_scores

model = load_model('/path/to/model.pt', dataset='flower', device='cpu').eval()
with torch.inference_mode():
    vectors = model.encode(images)
    middle, deep, shallow = cosine_scores(vectors, way=5, shot=1)
    prediction = (middle + deep + shallow).argmax(-1)
```

`images` is an RGB-normalized tensor of shape `[N, 3, 84, 84]`. Support images come first, grouped by class; query images follow.

## Checkpoints

The released files are in the sibling directory `../C3-SP-weights/`. Its `manifest.json` maps each dataset and evaluation setting to its checkpoint and records the expected accuracy and file checksum. The weights are plain tensor dictionaries containing the complete model's inference state. They contain no optimizer, scheduler, random states, epoch, training configuration, source paths, or training history. BatchNorm running means/variances are preserved, while cumulative batch counters are zeroed; those counters do not affect `eval()` inference.

Different settings may use different checkpoints. Use the mapping below to reproduce the recorded results; a shared filename means that the same checkpoint serves those settings. These are checkpoint-specific evaluation results, rather than all four settings from a single universal checkpoint.

| Dataset | Setting | Accuracy (%) | Checkpoint relative to `C3-SP-weights/` |
|---|---|---:|---|
| `cub_raw` | `5w1s` | 87.53750 | `cub_raw/c3sp_5w1s.pt` |
| `cub_raw` | `5w5s` | 94.60750 | `cub_raw/c3sp_5w5s.pt` |
| `cub_raw` | `50w1s` | 56.59469 | `cub_raw/c3sp_50w1s.pt` |
| `cub_raw` | `50w5s` | 74.55025 | `cub_raw/c3sp_5w5s.pt` |
| `flower` | `5w1s` | 86.88187 | `flower/c3sp_5w1s.pt` |
| `flower` | `5w5s` | 95.96188 | `flower/c3sp_5w1s.pt` |
| `flower` | `25w1s` | 67.01925 | `flower/c3sp_25w1s.pt` |
| `flower` | `25w5s` | 86.18100 | `flower/c3sp_25w1s.pt` |
| `stanford_car` | `5w1s` | 91.07750 | `stanford_car/c3sp_5w1s.pt` |
| `stanford_car` | `5w5s` | 97.50188 | `stanford_car/c3sp_5w5s.pt` |
| `stanford_car` | `49w1s` | 68.10931 | `stanford_car/c3sp_49w1s.pt` |
| `stanford_car` | `49w5s` | 86.52800 | `stanford_car/c3sp_49w5s.pt` |
| `stanford_dog` | `5w1s` | 81.54875 | `stanford_dog/c3sp_5w1s.pt` |
| `stanford_dog` | `5w5s` | 91.46687 | `stanford_dog/c3sp_5w5s.pt` |
| `stanford_dog` | `30w1s` | 52.27344 | `stanford_dog/c3sp_5w1s.pt` |
| `stanford_dog` | `30w5s` | 70.97312 | `stanford_dog/c3sp_5w1s.pt` |

Keep the folders alongside each other:

```text
projects/
  C3-SP-source/
  C3-SP-weights/
    manifest.json
    SHA256SUMS
    cub_raw/
    flower/
    stanford_car/
    stanford_dog/
```

The loader accepts tensor-only weights and existing complete C3-SP checkpoint wrappers containing `model` or `state_dict`. Keys are loaded strictly after removing only the explicitly unused projection MLPs and, on Flowers/Cars, the unused shallow collaborative gate. Remaining tensor names and the complete forward computation are preserved.

To export compact tensor-only weights for distribution:

```bash
python export_weights.py --dataset flower --checkpoint /path/to/checkpoint.pt \
  --output ../C3-SP-weights/flower/model.pt
```

Training this package creates a final checkpoint from the fixed-length run. Evaluate the corresponding supplied checkpoint when reproducing its recorded predictions.

## Layout

```text
c3sp/backbone.py    ResNet-12 and DropBlock
c3sp/modules.py     calibration, spatial fields, consensus/context pooling
c3sp/model.py       complete C3-SP and three-branch scoring
c3sp/data.py        transforms and episode sampling
c3sp/losses.py      Intra-Inter training objective
c3sp/training.py    fixed-length training and resume
c3sp/evaluation.py  fixed-weight episodic evaluation
configs/           dataset training defaults
splits/            explicit training/test class lists
train.py           training entry point
evaluate.py        evaluation entry point
predict.py         single-query inference
prepare_data.py    deterministic test-crop caching
export_weights.py  tensor-only checkpoint export
```

## Acknowledgement

This work builds on [SCEG](https://github.com/Legenddddd/SCEG), the official implementation of *From Few-way to Many-way: Rethinking Few-shot Fine-grained Image Classification*. See `LICENSE` and `NOTICE` for attribution.
