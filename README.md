# EgoCastPlus

Extensions of **EgoCast: Forecasting Egocentric Human Pose in the Wild** (WACV 2025).

**[Results Spreadsheet](https://docs.google.com/spreadsheets/d/1oH14NKC0AGegY9qkGe1SKLSud07v8xyFZx8HXCjSo64/edit?usp=sharing)
[Original Project page](https://bcv-uniandes.github.io/egocast-wp/) &bull;
[arXiv](https://arxiv.org/abs/2412.02903)**

<table>
    <tr>
        <td>
            Maria Escobar<sup>1</sup>, Juanita Puentes<sup>1</sup>, Cristhian Forigua<sup>1</sup>, Jordi Pont-Tuset<sup>2</sup>, Kevis-Kokitsi Maninis<sup>2</sup>, Pablo Arbelaez<sup>1</sup>.
            <strong>EgoCast: Forecasting Egocentric Human Pose in the Wild.</strong>
            WACV, 2025.
        </td>
    </tr>
</table>
<sup>1</sup><em>Universidad de Los Andes</em>, <sup>2</sup><em>Google DeepMind</em>

---
## Contents

1. [Overview](#overview)
2. [Branch status: this branch vs `main`](#branch-status-this-branch-vs-main)
3. [Setup](#1-setup)
4. [Dataset](#2-dataset)
5. [Stage 1: current-frame estimation](#3-stage-1-current-frame-estimation)
6. [Stage 2: forecasting](#4-stage-2-forecasting)
7. [Ground-truth cleaning](#5-ground-truth-cleaning-gt_clean)
8. [Results so far](#6-results-so-far)
9. [Option reference](#7-option-reference)
10. Details: [padding](#details-padded-windows-time-gaps-and-sequence-options) &bull; [diffusion forecaster](#details-diffusion-inpainting-forecaster-and-best-of-k-mpjpe) &bull; [top-3 hypotheses](#details-top-3-pose-hypotheses-with-confidences-stage-1)
11. [Repository map](#repository-map)

---
## Overview

EgoCast forecasts full-body 3D pose from an egocentric (Aria) headset, using the headset trajectory and optionally the ego video.

**The method uses proprioception and visual streams to estimate 3D human pose.**
- **Bottom, stage 1 (current-frame estimation):** ground-truth body poses are not available in real use, so a current-frame module estimates the 3D pose at time _t_ from camera poses and visual cues.
- **Top, stage 2 (forecasting):** a forecasting head takes the previous camera poses and the stage-1 pose predictions, and estimates the future 3D poses from _t+1_ to _t+n_.

The two stages are trained separately. Stage 2 never backpropagates into stage 1. It reads stage-1 predictions that were exported once to JSON and cached.

```
stage 1:  headset trajectory (20 frames) + ego video (16 frames) [+ depth]
              -> 17-joint skeleton at frame t                       (main_train_egocast.py, model: egocast)
                    |
                    v  exported once to <run>/stage1_preds/{split}_pred_<ckpt>.json
stage 2:  80 past frames of [stage-1 skeleton 51 + headset pose 7]
              -> 15 future frames of [skeleton 51 + headset pose 7] (main_train_egocast.py, model: egocast_forecast
                                                                     or egocast_diffusion)
```

---
## Branch status: this branch vs `main`

This README describes branch **`aj_extensions6`**. It already contains most of `main` through earlier merges. The two branches still differ:

| Feature | `main` | this branch |
|---|:-:|:-:|
| Original EgoCast stage 1 / stage 2, padding, gt_clean, VideoMAE V2-S backbone | ✓ | ✓ |
| Forecast velocity output, relative input, augmentation (`netG.velocity`, `netG.rel_input`, `train.vel_loss_weight`, `datasets.train.aug_rot`, `aug_noise`) | ✓ | **✗** |
| `main_test_baselines.py` (last-pose / constant-velocity baselines), `visualize_augmentation.py` | ✓ | ✗ |
| `options/jinhee_experiments/*`, `docs/jh_extensions/` (write-up of the velocity/augmentation ablation) | ✓ | ✗ |
| Depth branch, token-fusion, per-joint uncertainty, motion positional embedding, quaternion alignment, bf16 AMP | ✗ | ✓ |
| Diffusion inpainting forecaster (`model: egocast_diffusion`), best-of-K MPJPE | ✗ | ✓ |
| Top-3 hypotheses with confidence scores, `main_dump_stage1.py` | ✗ | ✓ |
| Resume from a chosen iteration (`train.resume_iter`), `best_G.pth` saved on val | ✗ | ✓ |

> **Warning:** the config parser ignores keys it doesn't know. Configs that set `aug_rot`, `aug_noise`, `vel_loss_weight`, `velocity` or `rel_input` therefore run on this branch **without** those features, and without any error. That includes the `*_motion_diffusion*.json` configs and `options/aj_backtracking/diffusion.json`. To use those features, merge `main` first: `git merge main`. Don't do it while a job from this checkout is running.

To read `main`'s version of a file without switching branches:

```bash
git show main:docs/jh_extensions/README.md | less
git show main:main_test_baselines.py > /tmp/main_test_baselines.py
```

---
## 1. Setup

All commands below run from the repo root with the `egocast` env active.

```bash
git clone git@github.com:aadishjoshi/EgoCastPlus.git
cd EgoCastPlus
conda create -n egocast python=3.11 -y
conda activate egocast
pip install .
pip install scipy opencv-python tensorboard transformers   # gt_clean, frame extraction, logging, depth maps
```

**Pretrained backbones go in `model_zoo/`:**

| File | Used by | Source |
|---|---|---|
| `model_zoo/egovlp.pth` | `video_backbone: "spacetimetransformer"` (original EgoCast) | [EgoVLP checkpoint](https://drive.google.com/file/d/1-cP3Gcg0NGDcMZalgJ_615BQdbFIbcj7/view) ([repo](https://github.com/showlab/EgoVLP)) |
| `model_zoo/vit_s_k710_dl_from_giant.pth` | `video_backbone: "videomae_v2_s"` | `vit_s_k710_dl_from_giant.pth` in the [VideoMAE V2 model zoo](https://github.com/OpenGVLab/VideoMAEv2/blob/master/docs/MODEL_ZOO.md) (ViT-S distilled from ViT-g, fine-tuned on K710) |

```bash
mkdir -p model_zoo
ls model_zoo/   # expect: egovlp.pth  vit_s_k710_dl_from_giant.pth
```

**Machine-specific settings in every config:**
- **`datasets.*.dataroot`** is `/home/jmk445/datasets/egodataset/dataset`. Edit it, or rewrite it everywhere (step 2.3).
- **`gpu_ids`** is written into `CUDA_VISIBLE_DEVICES` by the option parser (`utils/utils_option.py:94`). It overrides any `CUDA_VISIBLE_DEVICES=` you put before a `main_train_egocast.py` command, so choose GPUs in the config. `main_dump_stage1.py` and `precompute_depth.py` are the exceptions: they take their GPU from the environment or `--gpu`.
- **`wandb_mode`:** `"disabled"` in most configs. TensorBoard logs go to `<path.root>/<task>/tensorboard` unless `"tensorboard": false`.

---
## 2. Dataset

The data is [Ego-Exo4D](https://ego-exo4d-data.org/) v2: ego-pose body annotations, camera poses and 448p ego video. See the [download docs](https://docs.ego-exo4d-data.org/download/).

### 2.1 Download

The `egoexo` command that `pip install .` registers in the `egocast` env doesn't work: it needs the `ego4d` package, which this repo doesn't contain. Use a separate small env for the download:

```bash
conda create -n egoexo python=3.11 -y
conda run -n egoexo pip install ego4d
DATA=/home/jmk445/datasets/egodataset/dataset          # where the dataset goes
conda run -n egoexo egoexo -o $DATA --parts metadata
conda run -n egoexo egoexo -o $DATA --parts annotations --benchmarks egopose
conda run -n egoexo egoexo -o $DATA --parts downscaled_takes/448 --benchmarks egopose
```

Part names change between CLI versions. If one is rejected, check `conda run -n egoexo egoexo --help`.

Expected layout:

```
$DATA/
  takes.json  captures.json  metadata.json ...
  annotations/ego_pose/{train,val,test}/body/annotation/<take_uid>.json
  annotations/ego_pose/{train,val,test}/camera_pose/<take_uid>.json
  takes/<take_name>/frame_aligned_videos/downscaled/448/aria*.mp4
  image_takes/aria_214/<take_uid>/<frame>.png              <- step 2.2
  image_takes/aria_214_depth/<take_uid>/<frame>.png        <- step 3.1d, depth runs only
```

### 2.2 Extract frames

`video2frame.py` has the dataset path hard-coded (lines 24, 37, 84, 85). Rewrite it to `$DATA`, then run it:

```bash
DATA=/home/jmk445/datasets/egodataset/dataset
sed -i "s#/home/jmk445/datasets/egodataset/dataset#$DATA#g" video2frame.py
python video2frame.py      # writes $DATA/image_takes/aria_214/<take_uid>/<frame>.png, annotated frames only
```

### 2.3 Point the configs at your dataset

Only needed if `$DATA` is not `/home/jmk445/datasets/egodataset/dataset`:

```bash
DATA=/path/to/dataset
grep -rl "/home/jmk445/datasets/egodataset/dataset" options visualize_*.py tools | xargs sed -i "s#/home/jmk445/datasets/egodataset/dataset#$DATA#g"
```

---
## 3. Stage 1: current-frame estimation

Predicts the 17-joint skeleton at the current frame from the headset trajectory, optionally with ego video and depth.

### 3.1 Train

Every run writes to `<path.root>/<task>/`:
- `models/<iter>_G.pth` every `checkpoint_save` iterations;
- `models/best_G.pth` on the best val MPJPE;
- `train.log` and `options/`;
- TensorBoard logs in `tensorboard/`.

**a) Original EgoCast**

```bash
# IMU only (headset trajectory). The plateau-lr variant reached 20.3 cm val
python main_train_egocast.py -opt options/train_egocast_imu.json
python main_train_egocast.py -opt options/aj_experiments/train_egocast_imu_plateau.json

# + ego video, EgoVLP SpaceTimeTransformer. The aj_experiments variant reached 14.4 cm val
python main_train_egocast.py -opt options/train_egocast_video.json
python main_train_egocast.py -opt options/aj_experiments/train_egocast_video.json
```

**b) VideoMAE V2-S backbone ("NewBaseline", 13.84 cm val)**

This run has no config under `options/`. Its config is saved with its weights:

```bash
python main_train_egocast.py -opt weights/NewBaseline/EgoCast_Video_VideoMAEv2s/EgoCast/options/train_egocast_video_videomae_261115_224140.json
```

It trains from scratch for 50k iters (Adam 1e-4, plateau on val) and writes to `results/EgoCast_Video_VideoMAEv2s`, with `gt_clean` on for the train split. Its `best_G.pth` (`weights/NewBaseline/EgoCast_Video_VideoMAEv2s/EgoCast/models/best_G.pth`) is the init for the runs below.

**c) Top-3 hypotheses with confidence scores** ([details](#details-top-3-pose-hypotheses-with-confidences-stage-1), [math](cfm_newarchitecture.md))

```bash
# 3 hypotheses, score head detached (best: 13.8956 cm @ 50k)
nohup python main_train_egocast.py -opt options/aj_experiments/train_egocast_video_videomae_mh3_detach.json \
  > logs/top_3_poses_detach.log 2>&1 &

# warm-restart fine-tune of the run above at lr 2.5e-5 (13.877 cm @ 6k, in progress)
nohup python main_train_egocast.py -opt options/aj_experiments/train_egocast_video_videomae_mh3_detach_ft.json \
  > logs/top_3_poses_detach_ft.log 2>&1 &
tail -f logs/top_3_poses_detach_ft.log
```

`train_egocast_video_videomae_mh3.json` is the first version, without the detached score head (14.00 cm).

**d) Depth branch + per-joint uncertainty**

Precompute depth maps once with Depth-Anything-V2-Small. They're written next to the frames as `image_takes/aria_214_depth`. The script skips existing outputs, so it can be resumed. Shard it across GPUs:

```bash
DATA=/home/jmk445/datasets/egodataset/dataset
python precompute_depth.py --dataroot $DATA                                   # one GPU
for i in 0 1 2 3; do                                                          # or 4 GPUs in parallel
  nohup python precompute_depth.py --dataroot $DATA --gpu $i --shard $i --num_shards 4 > depth_$i.log 2>&1 &
done
```

Then train:

```bash
# VideoMAE + depth, concat fusion, Laplace uncertainty, fine-tuned from NewBaseline (13.84 cm)
python main_train_egocast.py -opt options/ajoshi_experiments/train_egocast_video_depth_concat_unc_ft_newbaseline.json

# same + motion positional embedding + quaternion sign alignment, fine-tuned from the run above (13.83 cm, best stage 1)
python main_train_egocast.py -opt options/ajoshi_experiments/train_egocast_video_depth_concat_unc_ft_rot_pe.json

# from scratch: concat fusion (14.56 cm) / token-transformer fusion (15.21 cm)
python main_train_egocast.py -opt options/ajoshi_experiments/train_egocast_video_depth_concat_unc.json
python main_train_egocast.py -opt options/aj_experiments/train_egocast_video_depth_unc.json

# token-transformer fusion fine-tuned from NewBaseline (15.23 cm)
python main_train_egocast.py -opt options/ajoshi_experiments/train_egocast_video_depth_transformer_unc_ft_newbaseline.json
```

With `netG.uncertainty`, the model also predicts a per-joint Laplace scale *b*. It's trained with the NLL `|pred - gt|_1 / b + 3 log b`, after `train.uncertainty_warmup` iterations of plain L1. The exported predictions then contain `log_b`, which stage 2 can read (`stage1_uncertainty`, [4.3](#43-stage-1-uncertainty-as-input)).

### 3.2 Resume or fine-tune

**Resume an interrupted run.** Rerun the same command. The script loads the highest-numbered `<iter>_G.pth` in `<path.root>/<task>/models/` and continues from that iteration. To pick a specific one, set it in the config:

```jsonc
"train": { ..., "resume_iter": 45000 }   // loads models/45000_G.pth, fails if it's missing
```

Things to know:
- **Only `G` is saved by default.** The optimizer is saved only with `train.G_optimizer_reuse: true`, and the EMA only with `train.E_decay > 0`.
- **The LR scheduler state is never saved.** A resumed run restarts at `G_optimizer_lr`. If the plateau scheduler had already lowered it, set `G_optimizer_lr` to the last `lr:` value in `train.log` first:
  ```bash
  grep -o "lr:[ ]*[0-9.e+-]*" logs/top_3_poses_detach.log | tail -1
  ```
- **The best val score isn't restored.** If the resume iteration is a test step, that step's validation is rerun first, so `best_G.pth` starts from the right score. Back it up anyway:
  ```bash
  cp -p results/<run>/EgoCast/models/best_G.pth results/backups/<run>_best_G.pth
  ```
- **To continue past the end** of a finished run, raise `max_iter`.

**Fine-tune into a new run.** Copy the config, set a new `path.root`, and point `path.pretrained_netG` at the checkpoint. Iterations count from 0. `train_egocast_video_videomae_mh3_detach_ft.json` is an example.

### 3.3 Test and visualize

`main_test_egocast.py` evaluates `path.pretrained_netG` on the test split of the config. It writes `<path.root>/<task>/videos/{split}_pred.json` and `{split}_gt.json`.

> **Before running:** `test_egocast_video_videomae_corrected.json` points at `weights/exntesion3_VideoMAEv2S/...`, which no longer exists. Set its `path.pretrained_netG` to the checkpoint you want, e.g. `weights/NewBaseline/EgoCast_Video_VideoMAEv2s/EgoCast/models/best_G.pth`.

```bash
python main_test_egocast.py -opt options/aj_experiments/test_egocast_video_videomae_corrected.json
python visualize_results.py --results_dir results/EgoCast_Video_VideoMAEv2s_TEST_corrected/EgoCast/videos --split val \
    --out_dir results/EgoCast_Video_VideoMAEv2s_TEST_corrected/EgoCast/visualizations --select worst --num_takes 3
```

The original IMU and EgoVLP test configs (`options/test_egocast_imu.json`, `options/test_egocast_multiprocessing.json`) point at `models/1000_G.pth`. Edit `path.pretrained_netG` there too.

```bash
python main_test_egocast.py -opt options/test_egocast_imu.json
python main_test_multiprocessing.py -opt options/test_egocast_multiprocessing.json
```

`visualize_results.py` flags: `--takes <uid or name substring...>`, `--num_takes N`, `--select first|best|worst|random|diverse`, `--stride`, `--max_frames`, `--no_gif`, `--summary_only`, `--workers`.

### 3.4 Export stage-1 predictions for stage 2

Stage 2 exports them by itself on its first run (`stage1.root` / `stage1.checkpoint`). To export ahead of time, or to keep the top-3 hypotheses, use `main_dump_stage1.py`. Run it with one GPU visible: it goes through the takes one at a time.

```bash
CUDA_VISIBLE_DEVICES=0 python main_dump_stage1.py -opt options/aj_experiments/dump_stage1_videomae_newbaseline.json
CUDA_VISIBLE_DEVICES=0 python main_dump_stage1.py -opt options/aj_experiments/dump_stage1_videomae_mh3.json
```

This writes `<stage1.root>/stage1_preds/{train,val}_pred_<checkpoint>.json`. The format is described in [Dump format](#dump-format). To export the MH3 Detach run, copy `dump_stage1_videomae_mh3.json` and set `stage1.root` to `results/EgoCast_Video_VideoMAEv2s_MH3_Detach/EgoCast`.

---
## 4. Stage 2: forecasting

Input: `window_size` (80) past frames of [stage-1 skeleton (51) + ground-truth headset pose (7 with `use_rot`)], 58 values per frame. Output: the next `future_frames` (15) frames of skeleton + headset pose. Pose annotations are at 10 fps, so 15 frames = 1.5 s.

**On the first run**, the stage-1 model in `stage1.root` is run over every train and val take. The predictions are cached in `stage1.preds_dir`, which defaults to `<path.root>/<task>/stage1_preds/{split}_pred_<checkpoint>.json`. Later runs reuse that cache.

> **The cache file name encodes only the checkpoint name** (`best_G`), not the run. Delete the cache, or point `preds_dir` somewhere else, whenever you change `stage1.root`.

### 4.1 Deterministic forecaster (original)

```bash
python main_train_egocast.py -opt options/aj_experiments/train_egocast_forecasting.json   # results/results_EgoCast_15Frames
```

Set `stage1.root` to the stage-1 run to use. Its folder must contain `options/` and `models/`.

```jsonc
"stage1": { "root": "weights/baseline/results/EgoCast_Video/EgoCast", "checkpoint": "best_G.pth" }
```

### 4.2 Padded windows, time gaps, positional encoding ([details](#details-padded-windows-time-gaps-and-sequence-options))

```bash
python main_train_egocast.py -opt options/aj_experiments/train_egocast_forecasting_pad.json  # results/results_EgoCast_15Frames_pad
```

### 4.3 Stage-1 uncertainty as input

The stage-1 per-joint `log b` (17 values) is appended to every past frame. This needs a stage-1 run trained with `netG.uncertainty`. The config uses `results/EgoCast_Video_Depth_Unc/EgoCast`.

```bash
python main_train_egocast.py -opt options/aj_experiments/train_egocast_forecasting_unc.json  # results/results_EgoCast_15Frames_unc
python main_train_egocast.py -opt options/aj_experiments/train_egocast_diffusion_unc.json    # diffusion variant
```

### 4.4 Diffusion inpainting forecaster ([details](#details-diffusion-inpainting-forecaster-and-best-of-k-mpjpe))

```bash
python main_train_egocast.py -opt options/aj_experiments/train_egocast_diffusion.json        # results/results_EgoCast_15Frames_diffusion
python main_test_forecast.py -opt options/aj_experiments/train_egocast_diffusion.json --test_stride 1
```

### 4.5 Motion-diffusion configs (need `main`)

- `train_egocast_forecasting_velocity_aug_motion_diffusion.json`
- `..._v2_corrected.json`
- `options/aj_backtracking/diffusion.json`

These are the diffusion forecaster with VideoMAE stage-1 predictions, `aug_rot`, `aug_noise` and `vel_loss_weight: 10`. **On this branch, the last three are ignored** (see [Branch status](#branch-status-this-branch-vs-main)). Their `pretrained_netG` / `preds_dir` paths also point at `results/aj_forecast_velocity_aug_motion_diffusion*` and `weights/NewBaseline/.../stage1_preds/`, which don't exist on this machine any more. Fix both before running.

### 4.6 Velocity output, relative input, augmentation (only on `main`)

The A/B/C ablation:
- **A, relative input:** inputs are relative to the last camera position.
- **B, velocity output:** the network predicts per-frame motion, integrated from the last pose.
- **C, augmentation:** vertical-axis rotation plus 2 cm input noise.

Best result: A+B+C at 19.77 cm vs 23.08 cm for the last input pose. These exist only on `main`. Read the write-up without switching branches:

```bash
git show main:docs/jh_extensions/README.md | less
```

### 4.7 Evaluate and visualize a forecaster

```bash
# val evaluation of best_G.pth (also writes videos/val_forecast_best_G.json and test_forecast.log)
python main_test_forecast.py -opt options/aj_experiments/train_egocast_forecasting_pad.json

# a specific checkpoint, every window, saving every 5th window for visualization
python main_test_forecast.py -opt options/aj_experiments/train_egocast_forecasting_pad.json \
    --checkpoint results/results_EgoCast_15Frames_pad/EgoExo/models/20000_G.pth --test_stride 1 --save_stride 5

# render
python visualize_forecast.py --forecast_json results/results_EgoCast_15Frames_pad/EgoExo/videos/val_forecast_best_G.json
python visualize_forecast.py --forecast_json results/results_EgoCast_15Frames_pad/EgoExo/videos/val_forecast_best_G.json \
    --select worst --num_takes 3 --stride 2
python visualize_forecast.py --forecast_json results/results_EgoCast_15Frames_pad/EgoExo/videos/val_forecast_best_G.json --summary_only
```

`main_test_forecast.py` flags:
- `--checkpoint` (default `best_G.pth`)
- `--test_stride`, `--save_stride`
- `--out` (default `videos/val_forecast_<checkpoint>.json`)

For diffusion models it loads the EMA weights `<iter>_E.pth` next to `<iter>_G.pth`.

Output of `visualize_forecast.py` goes to `<path.root>/<task>/forecast_visualizations/<json name>/`:
- **`summary/`:**
  - MPJPE vs horizon and per activity, against the last-pose baseline;
  - best and worst filmstrips;
  - `metrics.json`.
- **`<take_name>/`:** one image per saved window and a GIF of the take. Each image shows:
  - the ego frame;
  - a 3D view of the past, the forecast and the GT;
  - a bird's-eye view of the trajectory;
  - MPJPE vs horizon.

**What validation reports**, every `checkpoint_test` iterations, in `train.log` and TensorBoard:
- MPJPE over all forecast frames, and at each future frame (`val_future_MPJPE_cm/t+k`);
- MPJVE;
- the forecast camera-position error;
- MPJPE per activity;
- the last-input-pose baseline;
- with padding: full and padded windows separately;
- for diffusion: best-of-K.

`best_G.pth` is picked on MPJPE.

---
## 5. Ground-truth cleaning (`gt_clean`)

Some Ego-Exo4D body annotations are broken: bones several metres long, joints swapping sides, or whole takes like `uniandes_dance_002_*`. Setting `"gt_clean": true` in a dataset block cleans the raw annotations at load time, before any coordinate change (`utils/utils_gt_clean.py`):

1. **Split** at frame-id gaps > `max_gap`.
2. **Detect outlier joints**, by any of:
   - Hampel filter: distance to the rolling median;
   - torso-anchor distance;
   - bone length against the take median.
3. **Mask** outlier joints as unannotated. Whole frames are masked when they have > `max_bad_joints` outliers, and whole takes are dropped when > `drop_take` of their frames have one.
4. **Interpolate** masked joints over gaps of ≤ `max_fill` frames.
5. **Smooth** with a Savitzky-Golay filter (two-sided, so no lag).

`true` uses the defaults (`DEFAULTS` in `utils/utils_gt_clean.py`). A dict overrides individual keys, e.g. `"gt_clean": {"drop_take": 1.0}`. The stage-1 VideoMAE configs clean the **train split only**, so val numbers stay comparable with runs that don't clean.

```bash
python -W ignore tools/gt_clean_report.py train             # noise report: takes dropped, bad frames before/after
python -W ignore tools/gt_clean_examples.py docs/gt_clean 5 # before/after figures (one per activity)
```

Example figures are in `docs/gt_clean/`.

---
## 6. Results so far

### Stage 1: val MPJPE (cm, lower is better)

Best value in each log. The val split is never cleaned, so all rows are comparable.

| Run | Config | Init | Val MPJPE | Log |
|---|---|---|---|---|
| IMU only | `aj_experiments/train_egocast_imu_plateau.json` | scratch | 20.27 | `logs/run_20261023.log` |
| + video, EgoVLP | `aj_experiments/train_egocast_video.json` | scratch | 14.42 | `logs/run_20261030_1e4.log` |
| + video, VideoMAE V2-S (NewBaseline) | `weights/NewBaseline/.../options/*.json` | scratch | 13.84 | (log not in repo) |
| VideoMAE + depth, token fusion, uncertainty | `aj_experiments/train_egocast_video_depth_unc.json` | scratch | 15.21 | `logs/cfem_depth.log` |
| VideoMAE + depth, concat, uncertainty | `ajoshi_experiments/..._depth_concat_unc.json` | scratch | 14.56 | `logs/cfem_depth_concat.log` |
| VideoMAE + depth, token fusion, uncertainty | `ajoshi_experiments/..._depth_transformer_unc_ft_newbaseline.json` | NewBaseline | 15.23 | `logs/cfem_depth_transformer_concat_ft.log` |
| VideoMAE + depth, concat, uncertainty | `ajoshi_experiments/..._depth_concat_unc_ft_newbaseline.json` | NewBaseline | 13.84 | `logs/cfem_depth_concat_finetuned.log` |
| ... + motion pos. embedding + quat align | `ajoshi_experiments/..._depth_concat_unc_ft_rot_pe.json` | row above | **13.83** | `logs/cfem_depth_transformer_concat_ft_rot.log` |
| VideoMAE, 3 hypotheses | `aj_experiments/train_egocast_video_videomae_mh3.json` | NewBaseline | 14.00 (top-1) | `logs/top_3_poses.log` |
| VideoMAE, 3 hypotheses, score detached | `..._mh3_detach.json` | NewBaseline | 13.90 (top-1), 13.38 (oracle) | `logs/top_3_poses_detach.log` |
| ... warm restart, lr 2.5e-5 | `..._mh3_detach_ft.json` | row above | 13.88 @ 6k (running) | `logs/top_3_poses_detach_ft.log` |

### Stage 2: val MPJPE over 15 future frames (cm)

**Compare each row only with its own last-pose baseline.** The val windows differ between rows:
- **Padding:** with padding there are 36k windows, more than half of them padded.
- **`test_stride`:** diffusion runs evaluate a subset during training.
- **Stage-1 predictions:** each row reads a different stage-1 run.

| Run | Config | MPJPE | Best-of-5 | Last-pose baseline | Log |
|---|---|---|---|---|---|
| Deterministic | `train_egocast_forecasting.json` | 16.39 | – | 14.79 | `logs/run_forecasting_20261102_1e5.log` |
| Deterministic, padded | `train_egocast_forecasting_pad.json` | 23.79 | – | 28.43 | `logs/run_forecasting_pad_20261113_1e4.log` |
| Diffusion, padded | `train_egocast_diffusion.json` | 22.80 | 20.27 | 28.56 | `logs/run_forecasting_diffusion_20261115_1e4.log` |
| Motion diffusion v2 (VideoMAE stage 1, run with `main`'s augmentation) | `..._motion_diffusion_v2_corrected.json` | 25.39 | 22.85 | 39.71 | `logs/run_forecast_diff_jinhee_model_20261115_1e4_v2.log` |
| A+B+C velocity forecaster (`main` only) | `main: options/jinhee_experiments/train_egocast_forecasting_velocity_aug.json` | 19.77 | – | 23.08 | `main: docs/jh_extensions/README.md` |

---
## 7. Option reference

Options are JSON with `//` comments. Unknown keys are **ignored silently**.

### Stage 1, `netG`

| Key | Default | Meaning |
|---|---|---|
| `video_model` | `false` | RGB branch on |
| `video_backbone` | `"spacetimetransformer"` | `"spacetimetransformer"` (EgoVLP) or `"videomae_v2_s"` |
| `video_pretrained` | per backbone | backbone weights (`model_zoo/egovlp.pth` / `model_zoo/vit_s_k710_dl_from_giant.pth`) |
| `video_num_frames` | `16` | frames fed to VideoMAE, sampled uniformly from the window (even) |
| `video_freeze` | `false` | freeze the backbone |
| `video_grad_checkpoint` | `false` | gradient checkpointing of the VideoMAE blocks |
| `depth_model` | `false` | depth branch on precomputed depth maps (needs `datasets.*.depth_folder`) |
| `depth_dim` | `256` | depth embedding size |
| `depth_pretrained` | `true` | ImageNet init of the depth encoder |
| `fusion` | `"concat"` | `"concat"` or `"transformer"` (TokenFusion over the modality tokens) |
| `fusion_dim` / `fusion_layers` | `embed_dim` / `2` | TokenFusion width / depth |
| `motion_pos_embedding` | `false` | learned (zero-init) positional embedding on the head-pose tokens |
| `quat_align` | `false` | flip window quaternions to the last frame's hemisphere (`input_dim: 7`) |
| `aria_output` | `use_rot` | also regress the current headset pose (+7 outputs) |
| `uncertainty` | `false` | per-joint Laplace log-scale head (17 values) |
| `uncertainty_detach` | `false` | uncertainty head reads detached features |
| `num_hypotheses` | `1` | K pose hypotheses + score head (1 = original model) |
| `score_detach` | `true` | score head reads detached features |

### Stage 1, `train`

| Key | Default | Meaning |
|---|---|---|
| `G_optimizer_lr` | — | start lr (also the lr after a resume, see [3.2](#32-resume-or-fine-tune)) |
| `G_scheduler_type` | `"MultiStepLR"` | or `"ReduceLROnPlateau"` (`G_scheduler_monitor` `"val"`/`"train"`, `_patience`, `_gamma`, `_min_lr`) |
| `max_iter`, `checkpoint_test`, `checkpoint_save`, `checkpoint_print` | — | schedule, in iterations |
| `resume_iter` | latest | checkpoint iteration to resume from |
| `G_optimizer_reuse` | `false` | save/load the optimizer state with the checkpoints |
| `E_decay` | `0` | EMA of the weights (`<iter>_E.pth`) |
| `amp` | `null` | `"bf16"`: bf16 autocast in the training forward pass |
| `uncertainty_warmup` | `0` | iterations of L1 (NLL on the scale only) before the full Laplace NLL |
| `hyp_wta_eps` | `0.05` | total weight of the non-winning hypotheses |
| `hyp_score_weight` | `0.1` | weight of the score cross-entropy |

### Datasets (`datasets.train` / `datasets.test`)

| Key | Stage | Meaning |
|---|---|---|
| `dataroot` | both | Ego-Exo4D root |
| `dataset_type` | both | `egoexo` (stage 1), `egoexo_forecast` (stage 2) |
| `window_size` | both | past frames (stage 1: 20, stage 2: 80) |
| `video_model`, `use_aria`, `use_rot`, `coord` | both | input modalities, headset rotation as input, coordinate frame (`aria`, `global`, `null`) |
| `gt_clean` | both | `true` or a dict of overrides ([section 5](#5-ground-truth-cleaning-gt_clean)) |
| `depth_folder` | 1 | depth maps relative to `dataroot` (default `image_takes/aria_214_depth`) |
| `future_frames` | 2 | frames to forecast |
| `pred_input` | 2 | `true`: stage-1 predictions as input; `false`: GT skeletons |
| `stage1_uncertainty` | 2 | append the stage-1 `log b` (17) to every past frame |
| `min_past`, `min_future`, `max_gap`, `frame_rate` | 2 | padding ([details](#details-padded-windows-time-gaps-and-sequence-options)) |
| `norm` | 2, train | also an L1 term on skeletons relative to the camera |
| `test_stride`, `save_stride`, `fps` | 2, test | evaluate / save every N-th window; annotation fps (10) |

### Stage 2, `stage1`

| Key | Default | Meaning |
|---|---|---|
| `root` | — | stage-1 run dir (`options/` + `models/`) |
| `checkpoint` | `best_G.pth` | checkpoint to export |
| `preds_dir` | `<path.root>/<task>/stage1_preds` | cached predictions to read, or write if missing |

The stage-2 `netG` options (`pos_encoding`, `pooling`, `use_mask`, `time_scale`, and the diffusion keys) are listed in the detail sections below.

---
## Details: padded windows, time gaps and sequence options

All opt-in: with the new keys left out, the forecaster, dataset, losses and metrics behave as before, and existing checkpoints load.

### Why

With the original setup, the forecaster can only use a window that has `window_size` past frames and `future_frames` future frames:
- **Short takes are dropped.** At `window_size: 80` and `future_frames: 15`, 35 of the 216 val takes have fewer than 95 annotated frames and are never used. The first 79 frames of every kept take can't be an anchor either.
- **Windows can span large time gaps.** A window is 80 consecutive *annotated* frames, not 80 consecutive video frames. Where annotations are missing, one window can stitch together motion from moments up to ~10 minutes apart.
- **The forecaster had no positional encoding.** It reduced the sequence by flattening all tokens and average-pooling them into 256 values.

### What changed

| File | Change |
|---|---|
| `data/dataset_egoexo.py` (`Dataset_EgoExo_forecast`) | Windows with fewer real frames are padded: the past on the left, the future on the right. Sequences are cut at large frame-id gaps. Each sample also returns `past_mask`, `future_mask`, `dt` and `full`. |
| `models/network_future.py` | Optional positional encoding (window index and/or time to the anchor), new pooling modes, a learned pad embedding with an attention padding mask. |
| `models/model_egocast.py` (`ModelEgoCastForecast`) | Passes the masks and frame times to the network. The camera losses ignore padded future frames. |
| `utils/utils_forecast.py` | The camera-position error ignores padded frames. MPJPE and the baseline are also reported for full and padded windows separately. Only full windows are saved for `visualize_forecast.py`. |
| `utils/utils_stage1.py` | `stage1.preds_dir` reuses predictions cached by another run. |

### Options

**Dataset:**

| Key | Default | Meaning |
|---|---|---|
| `min_past` | `window_size` | Fewest real past frames (including the anchor) a window needs. Shorter pasts are left-padded. |
| `min_future` | `future_frames` | Fewest real future frames a window needs. Shorter futures are right-padded with `visible = 0`. |
| `max_gap` | `null` (never cut) | Largest jump between consecutive frame ids, in video frames, that still counts as continuous. Annotations are every 3 video frames, so `15` allows up to 4 missing poses. |
| `frame_rate` | `30` | Video frame rate of the frame ids, used for `dt`. |

**Network (`netG`):**

| Key | Default | Values |
|---|---|---|
| `pos_encoding` | `"none"` | `"none"`, `"learned"` (per window index), `"time"` (sinusoidal encoding of the time before the anchor + linear), `"learned+time"` |
| `pooling` | `"flatten"` | `"flatten"` (original), `"last"` (anchor token), `"mean"` (over real frames), `"cls"` (learned summary token) |
| `use_mask` | `false` | padded past frames get a learned pad embedding and are ignored by attention |
| `time_scale` | `10` | multiplies `dt` (seconds) before the time encoding |

**New sample fields:**

| Field | Shape | Meaning |
|---|---|---|
| `past_mask` | window | 1 for real past frames, 0 for padding |
| `dt` | window | time of each past frame relative to the anchor, in seconds (≤ 0) |
| `future_mask` | future | 1 for real future frames, 0 for padding |
| `full` | bool | every past and future frame is real |

**Val set sizes:**

| Settings | Takes | Windows (full / padded) |
|---|---|---|
| Original (no new keys) | 181 | 20,588 (20,588 / 0) |
| `min_past: 10`, `min_future: 1`, `max_gap: 15` | 214 | 36,041 (9,491 / 26,550) |

### Things to know

- **Not comparable with the original run.** With `max_gap: 15`, only 9,491 of the original 20,588 val windows are still full.
- **The pad embedding only matters with `pooling: "flatten"`.** With the mask on and `last`, `mean` or `cls` pooling, nothing reads padded positions.
- **Padding adds samples, not information.** Look at the full and padded errors separately.
- **Training draws one random anchor per take per epoch**, so short takes are sampled as often as long ones.

---
## Details: diffusion inpainting forecaster and best-of-K MPJPE

A separate model (`"model": "egocast_diffusion"`, `"net_type": "EgoCast_diffusion"`). It uses the same dataset, padding options and stage-1 predictions as the padded run.

### Why

- **The deterministic forecaster never beat the last-pose baseline** (16.4 vs 14.8 cm), and its error curve over the horizon was nearly flat.
- **The future is uncertain.** A generative model proposes several futures, and best-of-K measures whether one of them is close.

### How it works

- **Inpainting.** Past and future form one sequence of `window_size + future_frames` (95) frames × 58 values. The past is known, and the future is generated from noise.
- **Denoiser** (`models/network_diffusion.py`): a transformer over the sequence, with per-frame input `[values, observed flag]`. The diffusion step enters through adaLN-Zero, and padded past frames get a pad token and an attention mask.
- **Coordinates.** Positions are relative to the anchor camera position, so an untrained model forecasts "stay here".
- **Training.** A cosine schedule with 1000 steps. The loss is the deterministic forecaster's loss (skeleton L1, camera-relative skeleton L1, camera pose) on the predicted clean future.
- **Sampling.** DDIM with 50 steps and K = 5 forecasts per window, using the EMA weights (`E_decay`). The noise seed is reset at every evaluation.

### Options (`netG`)

| Key | Default | Meaning |
|---|---|---|
| `num_layer`, `embed_dim`, `nhead` | — | denoiser size (config: 6, 256, 8; 7.4M params) |
| `input_dim` | — | 51 + camera-pose size (58 with `use_rot`) |
| `dropout` | `0.1` | attention / MLP dropout |
| `diffusion_steps` | `1000` | training noise levels |
| `sampling_steps` | `50` | DDIM steps at test time |
| `ddim_eta` | `0` | `0` deterministic DDIM, `1` DDPM-like |
| `num_samples` | `5` | K in best-of-K |
| `data_scale` | `1.0` | anchor-relative positions are divided by this |
| `eval_point` | `"mean"` | forecast used for MPJPE and `best_G.pth`: `"mean"` of the K samples, or the first `"sample"` |
| `sample_seed` | `0` | sampling-noise seed |

### Things to know

- **Validation is slow.** It takes 5 samples × 50 passes, about 23 min for all 36k val windows on an L40S. Training therefore evaluates with `test_stride: 5`. Use `main_test_forecast.py --test_stride 1` for the full numbers.
- **With `eval_point: "mean"`, MPJPE is the error of the average of the K samples**, so best-of-5 is not guaranteed to be lower.
- **`best_G.pth` is picked on MPJPE**, not on best-of-5.
- **Models with one forecast count as K = 1** (best-of-5 = MPJPE).

---
## Details: top-3 pose hypotheses with confidences (stage 1)

The full loss derivation, a worked example and an architecture diagram are in [`cfm_newarchitecture.md`](cfm_newarchitecture.md).

### How it works

- **Network.** With `netG.num_hypotheses: K`, the last layer of the stabilizer outputs K × 51 values (K skeletons). A score head (`Linear → ReLU → Linear`, K logits) gives each hypothesis a confidence. With `score_detach: true` it reads detached features.
- **Loss (relaxed winner-take-all):**
  ```
  e_k   = mean L1 of hypothesis k over the annotated joints
  k*    = argmin_k e_k                          (no gradient)
  w_k   = 1 - eps for k*, eps / (K-1) for the others        eps = hyp_wta_eps = 0.05
  L     = sum_k w_k e_k  +  hyp_score_weight * CE(score logits, k*)     hyp_score_weight = 0.1
  ```
- **Init from a single-pose checkpoint.** The 51 outputs are tiled into K hypotheses, with a small perturbation on hypotheses 2..K. The score head starts uniform.
- **Test.** Hypotheses are sorted by score. `position`, and so the reported MPJPE, is the top-scored one.

### Training log

- **Per iteration:**
  - `wta_loss`: weighted pose loss;
  - `score_loss`: cross-entropy;
  - `top1_l1`: L1 of the top-scored hypothesis;
  - `score_acc`: how often the top-scored hypothesis is the closest one;
  - `global_orientation_loss`: L1 of the closest hypothesis.
- **Per validation**, a `Hypotheses MPJPE [cm]` line (TensorBoard `val/MPJPE_oracle_cm`, `val/MPJPE_weighted_cm`):
  - `top-1`: the reported MPJPE, used for `best_G.pth`;
  - `best-of-K (oracle)`: in every frame, the hypothesis closest to the GT;
  - `score-weighted mean`: the K hypotheses averaged with their softmax scores.

### Dump format

From `main_dump_stage1.py`:

```
{take_uid: {"take_name": ...,
            "body":      {frame: 17 x 3},          // top-scored hypothesis (= hyps[0])
            "hyps":      {frame: top_k x 17 x 3},  // best first
            "hyp_score": {frame: top_k},           // softmax scores, descending
            "log_b":     {frame: 17}}}             // only with netG.uncertainty
```

Dump option file:

| Key | Default | Meaning |
|---|---|---|
| `stage1.root` | — | stage-1 run dir |
| `stage1.checkpoint` | `best_G.pth` | checkpoint to export |
| `splits` | `["train", "val"]` | splits to dump |
| `top_k` | all K | hypotheses kept per frame |
| `out_dir` | `<root>/stage1_preds` | output dir |
| `overwrite` | `false` | re-export existing files |

`body` keeps the single-pose format, so the forecaster reads the file as `stage1_pred` unchanged.

### Things to know

- **Detach the score head.** Without it (first MH3 run), the score loss stayed at ln 3 (chance) for ~12k iterations while being 3–4× the pose loss, and top-1 stalled at 14.0–14.1 cm. With it, top-1 reached 13.90 cm.
- **The score head is the bottleneck.** Top-1 is 13.90 cm, but a perfect selector would reach 13.38 cm, and the score-weighted mean already reaches 13.78 cm.
- **If the hypotheses stay near-copies** (`score_acc` ≈ 1/K, `wta_loss` ≈ `top1_l1`), **lower** `hyp_wta_eps`, e.g. to 0.01–0.02. A larger eps pulls every head toward the same GT and makes them more alike.
- **`hyp_score` is a softmax over all K.** With `top_k < K` the kept scores sum to less than 1.
- **With `netG.uncertainty`, `log_b` is trained on the closest hypothesis** but exported once per frame.
- **The forecaster doesn't read `hyps` / `hyp_score` yet.**

---
## Repository map

| Path | What |
|---|---|
| `main_train_egocast.py` | training entry point for every model (`model`: `egocast`, `egocast_forecast`, `egocast_diffusion`) |
| `main_test_egocast.py`, `main_test_multiprocessing.py` | stage-1 evaluation, writes `videos/{split}_pred.json` |
| `main_test_forecast.py` | stage-2 evaluation of a checkpoint, writes `videos/val_forecast_<ckpt>.json` |
| `main_dump_stage1.py` | stage-1 prediction export (top-k hypotheses, `log_b`) |
| `precompute_depth.py` | Depth-Anything-V2 depth maps for the depth branch |
| `video2frame.py` | ego video → annotated frames |
| `visualize_results.py`, `visualize_forecast.py` | stage-1 / stage-2 figures and GIFs |
| `data/dataset_egoexo.py` | `Dataset_EgoExo_images` (stage 1), `Dataset_EgoExo_forecast` (stage 2) |
| `models/network.py` | stage-1 `EgoCast` (video / depth / fusion / uncertainty / hypotheses) |
| `models/video_backbones.py` | EgoVLP SpaceTimeTransformer, VideoMAE V2-S |
| `models/network_future.py`, `models/network_diffusion.py` | stage-2 deterministic forecaster, diffusion denoiser |
| `models/model_egocast.py`, `models/model_base.py` | training steps, losses, checkpoint save/load |
| `utils/utils_stage1.py` | stage-1 export and cache for stage 2 |
| `utils/utils_forecast.py` | stage-2 metrics |
| `utils/utils_gt_clean.py`, `tools/gt_clean_*.py` | GT cleaning and its reports |
| `options/` | configs: `aj_experiments/`, `ajoshi_experiments/`, `aj_backtracking/` |
| `logs/` | training logs of the runs in [Results](#6-results-so-far) |
| `weights/` | NewBaseline and baseline stage-1 runs, cached stage-1 predictions |
| `cfm_newarchitecture.md` | multi-hypothesis architecture and loss, with a worked example |

---
## Citations

```
@article{escobar2025egocast,
  author    = {Escobar, Maria and Puentes, Juanita and Forigua, Cristhian and Pont-Tuset, Jordi and Maninis, Kevis-Kokitsi and Arbeláez, Pablo},
  title     = {EgoCast: Forecasting Egocentric Human Pose in the Wild},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  year      = {2025},
}
```

## License and Acknowledgement

This project borrows heavily from [AvatarPoser](https://github.com/eth-siplab/AvatarPoser); we thank the authors for their contributions to the community.

## Website License
<a rel="license" href="http://creativecommons.org/licenses/by-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-sa/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-sa/4.0/">Creative Commons Attribution-ShareAlike 4.0 International License</a>.
