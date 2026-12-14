> **3Dtrees fork.** This is the [3Dtrees](https://3dtrees.earth) fork of
> [SmartForest-no/SegmentAnyTreeV2](https://github.com/SmartForest-no/SegmentAnyTreeV2) (NIBIO, MIT licence), used as
> the 3Dtrees tool **SegmentAnyTreeV2 1.0.0**. The model, weights and results are the authors'; please cite their paper
> (below). What the fork adds:
>
> - **Same model, faster and smaller.** Inference runs the same weights, architecture and per-layer math, but about
>   1.5× faster with 5× less GPU memory (FOR-instanceV2, 10 test plots on an RTX A6000: 1076 → 728 s, peak 36.7 →
>   7.4 GiB), and it fits a 16 GB Tesla T4 without flash-attn. Each change is an environment switch, on by default:
>   `SATV2_OPT_FPS`, `SATV2_OPT_ATTN_CHUNK`, `SATV2_OPT_DEC_QCHUNK`, `SATV2_OPT_TREE_ONLY_MASKS`,
>   `SATV2_OPT_LEAN_EXTRACT`, `SATV2_OPT_SKIP_UNUSED`, `SATV2_OPT_FUSION`; set one to `0` for the original code
>   path. Results stay within the model's own run-to-run noise.
> - **Many windows per forward pass.** Small windows (sparse or large-area tiles) are packed into one GPU pass of up
>   to 400,000 voxels, with batched decoder, query sampling and serialization; each window still sees only its own
>   points. A 7 M point TLS tile: 1706 → 412 s on an RTX A6000, GPU busy 40 → 75 %; dense plots, where the GPU is
>   already busy, stay as fast as before. Switches `SATV2_OPT_BATCH_VOXELS` (`0` = one window at a time),
>   `SATV2_OPT_DEC_BATCH`, `SATV2_OPT_VEC_PADDING`, `SATV2_OPT_FPS_BATCH`, `SATV2_OPT_OVERLAP` (candidate extraction
>   in worker threads), `SATV2_OPT_HILBERT_CUDA` (Hilbert codes in one CUDA kernel).
> - **Host memory no longer grows with the tile.** The input is read and the output written in chunks; the window
>   candidates (voxel ids as uint32) go to an unlinked temporary file in `$SATV2_SPILL_DIR` (default `$TMPDIR`)
>   as soon as each window is done, and their overlaps are computed in 36 m blocks instead of one matrix of all
>   candidates. On NEMO 2 a 77.7 M point tile now peaks at 13.5 GiB instead of 90.5 GiB of process memory (it runs
>   within a 24 GB Slurm limit; 1.0.0 needed 91 GiB), a 32.4 M point tile at 7.8 instead of 20.0 GiB and an 8.2 M
>   point tile at 5.3 instead of 11.2 GiB (Slurm MaxRSS), at the same run time; the fusion output is identical. The
>   temporary file needs about 6 bytes per candidate voxel id (16 GB for the 77.7 M point tile). `SATV2_SPILL=0` keeps the candidates in memory,
>   `SATV2_LEAN=0` restores the original consensus.
> - **Runs on every current NVIDIA data-centre GPU**: V100, T4, A100, A40/A6000, L40S, H100/H200 and Blackwell
>   (compute capability 7.0 to 12.0; PyTorch 2.8 with CUDA 12.8, a build gate checks every compiled extension).
>   flash-attn is used on compute capability 8.0 to 9.x; elsewhere the chunked fp32 attention runs.
> - **3Dtrees command line and image**: `ghcr.io/3dtrees-earth/segmentanytreev2:<version>` (Docker), weights
>   included, built on each release. Galaxy and Apptainer use this Docker image directly.
>
> ```bash
> docker run --gpus all -v $PWD:/data ghcr.io/3dtrees-earth/segmentanytreev2:1.0.0 \
>     python /src/run.py --dataset-path /data/plot.laz --output-dir /data/out    # --weights v2, --tta
> ```
>
> writes `out/plot_segmentanytreev2.laz` (all input attributes plus `PredInstance_SATv2`, tree id, 0 = no tree,
> `PredSemantic_SATv2`, 0 ground / 1 wood / 2 leaf, and `PredScore_SATv2`, the tree's score from the trees table,
> -1 = no tree) and `out/plot_trees.csv`. Input: LAS, LAZ or COPC (a COPC input gives a plain LAZ output). A tile
> with no points or no trees gives a valid output (all points 0 / -1, a trees table with only its header) and exit
> code 0; exit code 2 = input refused (unreadable, not LAS/LAZ, a dimension name that is a standard LAS field),
> 3 = no CUDA GPU. An input dimension with an output name is replaced. `PredScore_SATv2` is the score of the tile run that produced the point: when SmartTile merges
> tiles, a tree joined from several tiles can carry different scores on its parts.

# SegmentAnyTreeV2

**Individual tree and semantic segmentation of forest laser scanning point clouds, across sensors and platforms.**

SegmentAnyTreeV2 takes a 3-D point cloud of a forest plot (terrestrial, mobile, UAV or airborne laser scanning)
and returns, for every point, the tree it belongs to and whether it is ground, wood or leaf. It is a query-based
transformer network (Point Transformer v3 backbone, instance-aware query seeding, masked-attention mask decoder)
applied over the plot in overlapping windows whose predictions are fused into one segmentation.

![SegmentAnyTreeV2 architecture](docs/figures/architecture.png)

| FOR-instanceV2 test split (29 plots, 1,744 trees) | Precision | Recall | **F1** | MUCov | MWCov | mIoU |
|---|---:|---:|---:|---:|---:|---:|
| ForestFormer3D (official checkpoint, same evaluator) | 92.1 | 76.8 | 83.8 | 81.7 | 89.9 | 86.0 |
| SegmentAnyTreeV2, trained on FOR-instanceV2 only | 90.9 | 87.2 | 89.0 | 84.8 | 90.8 | 88.2 |
| **SegmentAnyTreeV2, trained on FOR-instance v3 (released model)** | **91.9** | **88.5** | **90.2** | **86.7** | **92.3** | **87.9** |

Instance metrics at IoU 0.5, pooled over all plots; single pass, mean of three evaluations. Inference runs at
about 37.5 s per million points on one NVIDIA A100 (peak GPU memory 14.7 GB).

---

## Contents

1. [Installation](#1-installation)
2. [Segment your own point clouds](#2-segment-your-own-point-clouds)
3. [Released models](#3-released-models)
4. [Reproduce the benchmark results](#4-reproduce-the-benchmark-results)
5. [Train a model](#5-train-a-model)
6. [How it works](#6-how-it-works)
7. [Troubleshooting](#7-troubleshooting)
8. [Repository layout](#8-repository-layout)
9. [Citation, license and acknowledgements](#9-citation-license-and-acknowledgements)

---

## 1. Installation

### Requirements

| | |
|---|---|
| Operating system | Linux x86-64 (tested on RHEL 9) |
| GPU | NVIDIA GPU with at least 16 GB memory for inference (tested on A100 40 GB); 40 GB per GPU for training with the released recipe |
| Driver | supporting CUDA 12.1 or newer |
| Python | 3.10 |
| CUDA toolkit | 12.1 (`nvcc`), needed once to compile the `pointops` extension |
| Git LFS | to download the model weights |

### Steps

```bash
# 1. get the code and the weights (the weights are stored with Git LFS, about 0.4 GB per model)
git lfs install
git clone https://github.com/maciekwielgosz/SegmentAnyTreeV2.git
cd SegmentAnyTreeV2
git lfs pull

# 2. create an environment with Python 3.10 (venv or conda)
python3.10 -m venv .venv && source .venv/bin/activate
#    or: conda create -n satv2 python=3.10 -y && conda activate satv2

# 3. make the CUDA 12.1 toolkit visible (on clusters typically: module load CUDA/12.1.1), then install
bash scripts/install.sh
```

`scripts/install.sh` installs PyTorch 2.5.1 (CUDA 12.1), torch-scatter, torch-cluster, spconv, flash-attention,
the Python requirements and compiles `pointops`, and finishes with an installation check:

```text
$ python -m segmentanytreev2.check_install
SegmentAnyTreeV2 installation check
  [ok] torch          2.5.1+cu121, CUDA 12.1, GPU: NVIDIA A100-SXM4-40GB
  [ok] spconv         2.3.8
  ...
  [ok] model          103.2 M parameters (segmentanytreev2_forinstance_v3.py)
  [ok] forward pass   400 queries on a random window
All required components work.
```

Run all commands from the repository root (the package `segmentanytreev2` and the bundled `pointcept` are imported
from there).

---

## 2. Segment your own point clouds

```bash
python -m segmentanytreev2.predict my_plot.laz
```

writes, in `predictions/`:

| File | Content |
|---|---|
| `my_plot_segmented.laz` | all input points with two new attributes: **`PredInstance`** (tree id 1..K, 0 = not a tree) and **`PredSemantic`** (0 ground, 1 wood, 2 leaf). LAS/LAZ input keeps its header and all original attributes. |
| `my_plot_trees.csv` | one row per tree: `tree_id`, `n_points`, position of the highest point (`top_x`, `top_y`, `top_z`), lowest point (`base_z`), `height_m` = top − base, and the model's confidence `score` |

More examples:

```bash
python -m segmentanytreev2.predict plots/                       # every point cloud in a directory
python -m segmentanytreev2.predict a.laz b.ply c.txt --out results/
python -m segmentanytreev2.predict my_plot.laz --format ply     # output format: laz, las, ply, npz, txt, csv
python -m segmentanytreev2.predict my_plot.laz --tta            # 4 rotations: ~4x slower, slightly better
python -m segmentanytreev2.predict my_plot.laz --weights weights/segmentanytreev2_forinstance_v2.pth
```

**Input formats:** LAS/LAZ, PLY, NumPy (`.npy` array or `.npz` with `xyz`; first three columns are x, y, z) and
text (`.txt`, `.xyz`, `.csv`, `.pts`: x y z in the first three columns, an optional header line). Only the
coordinates are used: no intensity, colour, return number or classification is needed.

**What the input should look like**

- Units in metres and z pointing up. Georeferenced coordinates (e.g. UTM) are fine: they are handled in double
  precision and written back unchanged.
- One file is one plot or tile of any size; large plots are processed window by window, so the GPU memory does
  not grow with the plot size (the CPU memory does; a 40-million-point plot runs on a node with 120 GB).
- Ground points should be included; no ground normalisation or height filtering is needed.
- The model was trained on terrestrial, mobile, UAV and airborne laser scanning of boreal, temperate and
  tropical forests (FOR-instance v3). It performs best on point densities and forest types similar to those.

**Reading the results**

```python
import laspy, numpy as np
las = laspy.read("predictions/my_plot_segmented.laz")
trees = np.asarray(las.PredInstance)        # 0 = not a tree
semantic = np.asarray(las.PredSemantic)     # 0 ground, 1 wood, 2 leaf
print(f"{trees.max()} trees")
```

In CloudCompare, open the LAZ file and select *PredInstance* as the scalar field (colour scale with random
colours) to see the individual trees.

**Options**

| Option | Default | Meaning |
|---|---|---|
| `--out DIR` | `predictions` | output directory |
| `--format` | `laz` for LAS/LAZ input, `ply` otherwise | output format |
| `--weights`, `--config` | released v3 model | another model (e.g. one you trained) and its config |
| `--tta` | off | 4 rotations about the vertical axis (0, 90, 180, 270°) |
| `--max-voxels N` | 1,200,000 | voxel cap per 12 m window; lower it if the GPU runs out of memory |
| `--no-flash` | off | run without flash-attention (if it could not be installed; results differ slightly) |

From Python:

```python
from segmentanytreev2.model import load_model
from segmentanytreev2.pipeline import InferenceSettings
from segmentanytreev2.predict import segment_points, DEFAULT_CONFIG, DEFAULT_WEIGHTS

model, _ = load_model(str(DEFAULT_CONFIG), str(DEFAULT_WEIGHTS))
tree_id, semantic, score = segment_points(model, xyz, InferenceSettings())   # xyz: (N, 3) float64 array
```

---

## 3. Released models

| File | Training data | FOR-instanceV2 test F1 | SHA-256 |
|---|---|---:|---|
| `weights/segmentanytreev2_forinstance_v3.pth` (**default**) | FOR-instance v3 training split (285 plots; ULS, ALS, TLS, MLS) | 90.2 | `045e1ee817257f04592ee6857da6d1860ff9bb5e640b8b8f91c3184f2b1e7fb0` |
| `weights/segmentanytreev2_forinstance_v2.pth` | FOR-instanceV2 training split only (48 plots; public) | 89.0 | `a213fa542980d82af4a7f069e15231aee8f797828f201052f706c10639ed1317` |

Both use `configs/segmentanytreev2_forinstance_v3.py` for inference (same network) and were trained with the same
recipe for the same number of optimizer steps (200 epochs, 8 × A100 40 GB, about 35 h). The v2 model is the one to
use for a fair comparison with methods trained on the public FOR-instanceV2 data only.

Results of the default model per region of the FOR-instanceV2 test split (single pass):

| Region | Plots | Trees | Precision | Recall | F1 | MWCov |
|---|---:|---:|---:|---:|---:|---:|
| CULS | 1 | 20 | 100.0 | 100.0 | 100.0 | 99.7 |
| NIBIO | 6 | 161 | 95.1 | 95.7 | 95.4 | 95.4 |
| NIBIO2 | 15 | 837 | 92.7 | 90.7 | 91.7 | 90.6 |
| NIBIO_MLS | 1 | 23 | 95.8 | 100.0 | 97.9 | 96.9 |
| RMIT | 1 | 64 | 84.8 | 87.5 | 86.2 | 85.8 |
| SCION | 2 | 43 | 100.0 | 100.0 | 100.0 | 96.1 |
| TUWIEN | 1 | 35 | 90.6 | 82.9 | 86.6 | 85.5 |
| BlueCat | 1 | 537 | 89.4 | 81.8 | 85.4 | 91.5 |
| Yuchen | 1 | 24 | 85.7 | 75.0 | 80.0 | 90.4 |

Per-plot results of both models: [`results/forinstance_v2_test_per_scene.csv`](results/forinstance_v2_test_per_scene.csv).

---

## 4. Reproduce the benchmark results

**1. Data.** FOR-instanceV2 is published with ForestFormer3D on Zenodo
([record 16742708](https://zenodo.org/records/16742708)). Download `train_val_data.zip` and `test_data.zip`, unzip
both into one directory and convert them:

```bash
python scripts/prepare_forinstance_v2.py --zenodo /path/to/zenodo_16742708 --out data/FOR-instanceV2
```

The result is `data/FOR-instanceV2/{train,val,test}/<plot>/{coord,segment,instance}.npy` (48 / 17 / 29 plots),
point for point identical to the data used in the paper.

**2. Evaluate.**

```bash
python -m segmentanytreev2.evaluate --split test --out runs/eval/v3_test
python -m segmentanytreev2.evaluate --split test --weights weights/segmentanytreev2_forinstance_v2.pth --out runs/eval/v2_test
```

Expected (default model): `POOLED over 29 scenes: TP/FP/FN 1541/137/203 precision 91.84 recall 88.36 F1 90.06`.
GPU inference is not bit-for-bit deterministic: repeated runs differ by a few trees in total (three evaluations in
the paper gave 90.06, 90.22 and 90.21 % F1). The run writes `scenes.csv` (one row per plot) and `summary.json`,
to compare with `results/forinstance_v2_test_per_scene.csv`. The full test split takes about 45 minutes on one
A100; `--scenes CULS,SCION` evaluates a subset.

**Metrics.** The evaluator follows ForestFormer3D's `final_eval.py` (and reproduces it exactly on its 28 test
plots): a predicted tree is a true positive if its point IoU with a reference tree is at least 0.5; precision,
recall and F1 are computed from TP, FP and FN summed over all plots. MWCov is the plot mean of the reference-point
weighted best IoU, MUCov the unweighted mean over reference trees, and mIoU the semantic IoU averaged over ground,
wood and leaf.

---

## 5. Train a model

### 5.1 Data layout

Training reads the same layout as evaluation:

```text
data/<dataset>/train/<plot>/coord.npy     (N, 3) float32   coordinates in metres
                            segment.npy   (N,)   int32     1 ground, 2 wood, 3 leaf, 0 unlabelled
                            instance.npy  (N,)   int32     tree id > 0, 0 = no tree
data/<dataset>/val/<plot>/...
```

- FOR-instanceV2: `scripts/prepare_forinstance_v2.py` (section 4).
- Your own labelled LAS/LAZ/PLY files:

  ```bash
  python -m segmentanytreev2.prepare my_train_plots/ --out data/my_dataset --split train \
      --semantic-field classification --semantic-map 2:1,3:3,4:3,5:3 --instance-field treeID
  python -m segmentanytreev2.prepare my_val_plots/ --out data/my_dataset --split val ...
  ```

  `--semantic-map` translates your class codes to 1 ground / 2 wood / 3 leaf (codes not listed become
  unlabelled and are ignored by the semantic loss). Without wood labels, map all vegetation to 3 (leaf).

### 5.2 Tree-weighted sampling (recommended)

Training crops are drawn more often from plots with many trees. The weights are a `scene_repeats` file:

```bash
python -m segmentanytreev2.scene_stats --data-root data/my_dataset --splits train --out runs/scene_stats.json
python -m segmentanytreev2.make_repeats --stats runs/scene_stats.json --mode trees --power 1.0 --max 45 \
    --out configs/repeats_my_dataset.json
```

and set `data.train.scene_repeats` to that file (or pass it at launch, below). The released models use
`configs/repeats_trees_p10_max45.json` (repeat ∝ number of trees, capped at 45); plots that are not listed are used
once per epoch.

### 5.3 Launch

```bash
# reproduce the FOR-instanceV2 model (8 GPUs, about 35 h on A100 40 GB)
SATV2_DATA=data/FOR-instanceV2 bash scripts/train.sh v2_run configs/segmentanytreev2_forinstance_v2.py

# your own data, starting from the released weights (fine-tuning), 4 GPUs
SATV2_DATA=data/my_dataset SATV2_GPUS=4 bash scripts/train.sh my_finetune configs/segmentanytreev2_forinstance_v2.py \
    weight=weights/segmentanytreev2_forinstance_v3.pth epoch=50 accumulate_steps=6 \
    data.train.scene_repeats=configs/repeats_my_dataset.json

# a 1-epoch smoke test
SATV2_DATA=data/FOR-instanceV2 bash scripts/train.sh smoke configs/segmentanytreev2_forinstance_v2.py epoch=1 data.train.loop=1
```

Any config value can be overridden as `key=value` after the config file. Useful settings:

| Setting | Released recipe | Notes |
|---|---|---|
| GPUs × `accumulate_steps` | 8 × 3 = 24 crops per step | keep the product at 24 when you change the number of GPUs (4 GPUs: `accumulate_steps=6`) |
| `epoch` | 200 | the ISA query seeding starts at epoch 30 (`model.isa_prepare_epoch`); before that the instance loss is off |
| `data.train.loop` | 6 (v3), 22 (v2) | crops per plot per epoch, before the scene repeats |
| `data.train.transform.10.max_points` | 380,000 | voxel cap per 16 m training crop; lower it (e.g. 250,000) for GPUs with less than 40 GB |
| `weight` | none | initial weights (fine-tuning) |

Environment variables of `scripts/train.sh`: `SATV2_DATA` (dataset root), `SATV2_GPUS`, `SATV2_RUNS` (output
root, default `runs`), `SATV2_STAGE=1` (copy the data to `/dev/shm` first), `SATV2_INDEX` (crop index, below) and
`SATV2_RESUME=runs/train/<run>/model/model_last.pth` (resume an interrupted run).

For datasets with very large plots (tens of millions of points), a spatial crop index makes crop loading much
faster: `python -m segmentanytreev2.build_index --data-root data/my_dataset --out data/index`, then train with
`SATV2_INDEX=data/index`.

### 5.4 Outputs

`runs/train/<run>/` holds `train.log`, TensorBoard events, the config, and `model/model_last.pth`,
`model/model_best.pth` (best validation AP50; validation uses the exponential moving average of the weights) and a
checkpoint every 20 epochs. The validation metrics in the log are computed on 16 m crops; for plot-level numbers run
`segmentanytreev2.evaluate` with `--weights runs/train/<run>/model/model_last.pth`. The released models are the
weights of the last epoch (epoch 200).

---

## 6. How it works

1. **Windows.** The plot is voxelized on a 0.1 m grid. Cylindrical windows of radius 12 m are placed every 3 m;
   each window is centred and passed through the network.
2. **Network.** A Point Transformer v3 U-Net (first pooling stride 4) computes a 128-d feature per voxel. A two-layer
   semantic head labels voxels as ground, wood or leaf; only wood and leaf voxels go to the instance branch
   (tree filter). Instance-aware sampling picks 400 seed voxels by farthest point sampling in a learned 5-D
   embedding, so the seeds lie on different trees; their features are the queries of a 6-layer masked-attention
   decoder that outputs one tree mask and a quality score per query. Each query is supervised by the tree under
   its seed (one-to-many supervision).
3. **Fusion.** Candidate trees from all windows are ranked by their score × agreement across windows, clustered at
   IoU 0.5 and fused by majority vote; clusters are accepted greedily unless more than 14.7 % of their voxels are
   already taken. Ground voxels are removed from trees, and trees with fewer than 20 points, shorter than 1.48 m or
   floating crown fragments are discarded. Semantic labels are the class with the highest summed probability over
   all windows.

All settings are in `segmentanytreev2/pipeline.py` (`InferenceSettings`); the paper's numbers use the defaults.

---

## 7. Troubleshooting

| Problem | Solution |
|---|---|
| `weights ... missing (run: git lfs pull)` or a 130-byte `.pth` file | the weights were not downloaded: `git lfs install && git lfs pull` |
| `nvcc not found` during installation | load or install the CUDA 12.1 toolkit (`module load CUDA/12.1.1`, or `conda install -c nvidia cuda-toolkit=12.1`) |
| `pointops` compiles for the wrong GPU, or the build machine has no GPU | set `TORCH_CUDA_ARCH_LIST`, e.g. `export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"`, and rerun `pip install ./libs/pointops --no-build-isolation` |
| flash-attn fails to install | `SATV2_SKIP_FLASH=1 bash scripts/install.sh`, then run inference with `--no-flash` |
| CUDA out of memory during inference | `--max-voxels 600000` (or lower) |
| CUDA out of memory during training | lower `data.train.transform.10.max_points` |
| `libpython3.10.so: cannot open shared object file` | the Python module used to create the environment must be loaded when using it |
| Few or no trees found | check units (metres) and orientation (z up); very sparse airborne data and plots without ground points are outside the training distribution |

---

## 8. Repository layout

```text
segmentanytreev2/        inference, evaluation and data tools (Python package)
  predict.py             segment your own point clouds
  evaluate.py            benchmark evaluation (paper protocol)
  pipeline.py            windowing, candidate extraction, fusion; InferenceSettings
  prepare.py             LAS/LAZ/PLY -> training/evaluation layout
  scene_stats.py, make_repeats.py, build_index.py   training data tools
  check_install.py       installation check
pointcept/               network, training engine and datasets (fork of Pointcept, MIT)
tools/train.py           training entry point (used by scripts/train.sh)
configs/                 training/inference configs, scene lists, sampling weights
libs/pointops/           CUDA extension (from Pointcept)
scripts/                 install.sh, train.sh, prepare_forinstance_v2.py
weights/                 released models (Git LFS)
results/                 reference per-plot and per-region results
```

---

## 9. Citation, license and acknowledgements

If you use SegmentAnyTreeV2, please cite:

```bibtex
@article{wielgosz2026segmentanytreev2,
  title   = {SegmentAnyTreeV2: Scaling Transformer-Based Tree Instance Segmentation Across Sensors, Platforms, and Forests},
  author  = {Wielgosz, Maciej and Puliti, Stefano and Astrup, Rasmus},
  journal = {arXiv preprint arXiv:2606.08206},
  year    = {2026},
  doi     = {10.48550/arXiv.2606.08206},
  url     = {https://arxiv.org/abs/2606.08206}
}
```

The code is released under the MIT license (`LICENSE`). The network and training engine build on
[Pointcept](https://github.com/Pointcept/Pointcept) and Point Transformer v3 (MIT, see
`pointcept/LICENSE_Pointcept`). Instance-aware query seeding and one-to-many supervision follow
[ForestFormer3D](https://github.com/SmartForest-no/ForestFormer3D); the decoder follows Mask2Former and OneFormer3D.
The FOR-instanceV2 data are provided by the ForestFormer3D authors on Zenodo.
