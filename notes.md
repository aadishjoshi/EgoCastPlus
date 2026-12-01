# EgoCastPlus — code flow notes

Notes from walking through the two-stage pipeline (stage 1: current-pose estimation, stage 2: forecasting).
Config referenced: `options/aj_experiments/train_egocast_forecasting.json`.
Stage-1 run: `weights/baseline/results/EgoCast_Video/EgoCast/options/train_egocast_video_261030_100054.json`.

---

## 1. Input to the forecasting module (stage 2)

The forecaster gets a **past window of 80 frames**, each a **58-dim vector**: the 17-joint skeleton estimated by
stage 1 plus the Aria headset (camera) pose. No video/images.

Built in `Dataset_EgoExo_forecast.__getitem__` (`data/dataset_egoexo.py`):

```python
past = slice(anchor - window + 1, anchor + 1)      # frames up to and including the "anchor"
cond = cat([skel_in[past].reshape(window, -1),    # 80 x 51  (17 joints x xyz)
            aria[past]], dim=1)                    # 80 x 7   (xyz + quaternion, use_rot=true)
# cond: 80 x 58  -> batched B x 80 x 58  (matches netG.input_dim = 58)
```

| Part | Dims | Source |
|---|---|---|
| Skeleton (`skel_in`) | 51 | Stage-1 predictions when `pred_input: true`, else ground-truth skeletons |
| Aria pose (`aria`) | 7 | **Ground-truth** camera trajectory from EgoExo camera_pose annotations |

All in `coord: "aria"` (first-frame camera coordinates, see §4).

### Where the stage-1 skeletons come from
1. `main_train_egocast.py:224` — when `model == 'egocast_forecast'`, calls `prepare_stage1()` (`utils/utils_stage1.py:70`).
2. It loads the stage-1 run (`best_G.pth`), runs it over every take of each split, and caches results to
   `<path.root>/EgoExo/stage1_preds/{split}_pred_best_G.json`.
3. The dataset loads that JSON, keeps only frames that have a stage-1 prediction, and `to_coord()` converts
   the skeletons from stage-1 coordinates into this dataset's coordinates.

### Model (`models/network_future.py`, `EgoCast_future`)
```
B×80×58 → Linear(58→256) → TransformerEncoder (3 layers, 8 heads) → flatten (B × 80·256)
        → AdaptiveAvgPool1d(256) → Linear(256→256) → ReLU → Linear(256→58·15)
```

### Output / targets (`ModelEgoCastForecast`, `models/model_egocast.py:421`)
Output reshaped to **B × 15 × 58**:
- `[..., :51]` → 15 future skeletons (B×15×17×3)
- `[..., 51:]` → 15 future Aria poses (B×15×7)

Targets are **ground-truth** future skeletons/Aria poses for the next 15 frames; a `visible` mask excludes
unannotated joints from loss and MPJPE.

Sampling: train = one random anchor per take per epoch; val = every anchor of every take (`test_stride: 1`).

### Observations
- The past Aria input is ground truth, not predicted — only the skeleton comes from stage 1.
- `joint_rotation_decoder` in `network_future.py` is defined but unused in `forward`.

---

## 2. Is stage 1 fine-tuned or frozen during stage-2 training?

**Neither — it isn't part of the training graph at all.** Its outputs are precomputed once and stored on disk.

1. `prepare_stage1()` → `export_stage1_predictions()` (`utils/utils_stage1.py:28`) builds a separate stage-1
   model, runs it in test mode over every take, writes skeletons to JSON, then `del model`.
   If the JSON already exists, the export is skipped and the cache is reused.
2. The dataset reads the JSON into plain tensors (`skel_in`) — no autograd history.
3. `define_Model(opt)` (`main_train_egocast.py:271`) builds only `ModelEgoCastForecast` / `EgoCast_future`;
   the optimizer only sees forecaster params. `pretrained_netG: null` → forecaster trains from scratch.

### Implications
- Stage 1 cannot adapt to help forecasting; its errors are fixed input noise the forecaster must learn around.
- On the train split, stage 1 may have trained on the same takes → cleaner predictions at train time than on
  val (train/test input-noise mismatch). Check which splits stage 1 was trained on.
- **Stale cache risk:** the cache filename only encodes the checkpoint name (`best_G`), not the run. After
  retraining or switching stage 1, delete `results/results_EgoCast_15Frames/EgoExo/stage1_preds/`.
- End-to-end training would require loading the stage-1 net inside `ModelEgoCastForecast`, feeding raw
  inputs (images/IMU) for the whole 80-frame window, and adding its params to the optimizer — much more
  memory/compute per step.

---

## 3. Stage 1 vs stage 2

Stage 1 **estimates the pose at the current frame** from what the headset sees; stage 2 **forecasts the next
15 frames** from the estimated pose history. Same backbone idea (linear embed → 3-layer transformer, embed 256,
8 heads → MLP head), different everything else.

| | **Stage 1 — current-pose estimation** | **Stage 2 — forecasting** |
|---|---|---|
| Network | `models/network.py` (`EgoCast`) | `models/network_future.py` (`EgoCast_future`) |
| Model class | `ModelEgoCast` | `ModelEgoCastForecast` |
| Dataset | `egoexo` | `egoexo_forecast` |
| Past window | 20 frames | 80 frames |
| Motion input | Aria **position only**, 3-dim/frame (`single_joint: true`, `use_rot: false`) | Stage-1 skeleton (51) + Aria pos+rot (7) = 58-dim/frame |
| Video | **Yes** — `SpaceTimeTransformer` → 768-d feature | **No** (`video_model: false`) |
| Body pose in input | None — inferred from head motion + video | Yes — stage-1 estimates |
| Sequence reduction | **Last token** only (`x[:, -1]`) concat video feature | **Flatten all 80 tokens** (80×256) → `AdaptiveAvgPool1d(256)` |
| Output | 1 frame: 17×3 = 51 (last frame of window) | 15 future frames × 58 (skeleton + Aria pose) |
| Loss | L1 on last frame's visible joints | L1 on all 15 skeletons + Aria pos + Aria rot + camera-relative skeleton (`norm`) |
| Coordinates | `coord: null` (per-frame camera) | `coord: "aria"` (first-frame camera); stage-1 outputs converted |
| Training | End-to-end incl. video transformer | Separate; stage 1 precomputed, no grads |

- **Stage 1** solves "what is the body doing now?" — only head pose + camera view are available, so it
  needs video.
- **Stage 2** solves "how will this motion continue?" — extrapolates 15 frames (1.5 s at 10 fps). It never
  sees images, so visual cues about intent (e.g. reaching for an object) only arrive via stage-1 skeletons.

### Issue: stage-2 sequence reduction
Flattening 80×256 → 20,480 values and `AdaptiveAvgPool1d(256)` averages contiguous 80-element chunks: each
pooled value is the mean of 80 consecutive features of a single timestep, so each timestep is compressed to
~3 numbers and unrelated channels are mixed. This discards most of the transformer's output.
Better: last token (as stage 1), mean-pool over time (→256), or a learned query/CLS token. May partly explain
difficulty beating the "hold last pose" baseline (`MPJPE_baseline`) — compare in
`logs/run_forecasting_20261102_1e5.log`.

---

## 4. Are Aria position and rotation pelvis-centric?

**No.** Nothing is pelvis-centric. With `coord: "aria"`, both the Aria pose and the skeleton are in the
**Aria camera frame at the take's first annotated frame**.

`translate_poses` (`data/dataset_egoexo.py:190`); EgoExo `camera_extrinsics` are world→camera:

```python
T_first = extrinsics[first]                    # world -> cam_first
T = T_first @ inv(extrinsics[frame])           # cam_current -> cam_first
traj = T[:3, 3]                                # current camera position in first-camera frame
rot  = R.from_matrix(T[:3, :3]).as_quat()      # orientation relative to first frame, (x, y, z, w)
joints = T_first @ joint_world                 # skeleton, also in first-camera frame
```

- **Aria position**: headset location relative to the start of the take (starts at 0,0,0).
- **Aria rotation**: head rotation since the first frame (starts at identity quaternion).
- **Skeleton**: absolute positions in the same first-camera frame — not relative to pelvis or head.

There is no pelvis joint: the 17 EgoExo body joints are COCO-style (nose, eyes, ears, shoulders, elbows,
wrists, hips, knees, ankles). A pelvis root would have to be built, e.g. midpoint of the two hips.

### Where something is made relative
Only the `norm` loss in `ModelEgoCastForecast.compute_loss`: `skel - aria[..., None, :3]` →
**head/camera-relative, translation only**. Rotation is not removed; body orientation stays in first-camera axes.

### Caveats
1. **Stage 1 uses a different frame.** Its run has `coord: null`, so its Aria input is `T_world_camera_[:3, 3]`
   — the translation of the world→camera matrix, *not* the camera position (that would be `-Rᵀt`). Its
   skeleton targets are in the per-frame camera frame. Hence the forecasting dataset's `to_coord()` conversion.
2. **Quaternion sign ambiguity.** `q` and `-q` are the same rotation, but the L1 aria-rotation loss treats them
   as far apart. scipy doesn't enforce a consistent sign (e.g. `w ≥ 0`). Rotations within a take stay near
   identity so flips are probably rare, but if the aria rotation loss looks spiky, this is a likely cause.

---

## 5. How to get stage-1 confidence

Stage 1 outputs **no confidence** — it's a plain regressor (17×3 positions, L1 loss, no variance/score head).
Options, cheapest first:

1. **Empirical val error (no model change).** Compare `stage1_preds/val_pred_best_G.json` to GT:
   MPJPE per joint (wrists/ankles usually worst), per task, vs head-motion speed. Gives a fixed lookup,
   not per-frame confidence.
2. **Temporal jitter (no model change, per frame).** Stage 1 predicts frames independently, so its output
   wobbles where it's unsure. Use per-joint acceleration ‖p(t+1) − 2p(t) + p(t−1)‖ as a proxy; check that it
   correlates with real error on val.
3. **MC dropout (no retraining, weak here).** Run N passes with dropout on and use the spread. Catch: the motion
   `TransformerEncoder` has dropout 0.1 (PyTorch default), but the `SpaceTimeTransformer` video branch has
   `drop_rate = attn_drop_rate = drop_path_rate = 0` (`models/video_transformer.py:199`), so the video branch
   is deterministic and the spread understates uncertainty.
4. **Predict uncertainty directly (retrain; recommended).** Add a head for per-joint log-scale `log b` and
   train with Laplace NLL (reduces to L1 when b is constant):
   ```python
   loss = (|pred - gt|.sum(-1) / b + 3*log b) * visible
   ```
   Gives per-joint, per-frame confidence at no extra inference cost (aleatoric). Check calibration on val
   (predicted b ≈ observed |error|).
5. **Ensembles (most reliable, most expensive).** 3–5 stage-1 models with different seeds; disagreement =
   uncertainty (captures epistemic too). 3–5× training and export cost.

**Using it in stage 2:** append per-joint confidence to the forecaster input → 80 × (51 + 17 + 7) = 75-dim per
frame (`input_dim: 75`), so the forecaster can down-weight noisy joints.

**Plan:** start with 1 + 2 (cache only, quick); if confidence varies meaningfully, do 4.

---

## 5b. Implemented: stage-1 uncertainty + depth branch (all opt-in)

Every new switch defaults to off, so the old configs and checkpoints behave exactly as before.
Verified: the baseline `best_G.pth` reproduces its cached val predictions bit-for-bit.

**Stage 1** (`models/network.py:EgoCast`, `ModelEgoCast`), `netG` keys:
| key | values | effect |
|---|---|---|
| `uncertainty` | false / true | `uncertainty_head` → per-joint `log b` (17), appended to the output; loss = Laplace NLL `\|e\|₁/b + 3 log b` |
| `depth_model` | false / true | `DepthEncoder`: ResNet-18 (ImageNet, 1-ch conv1) per frame → temporal transformer → 256-d |
| `depth_dim` | 256 | depth embedding size |
| `fusion` | `concat` / `transformer` | concat motion(256)+rgb(768)+depth → MLP (original), or `TokenFusion` (1 token per modality + fusion token) |
| `fusion_layers` | 2 | TokenFusion depth |

- `train.uncertainty_warmup` (iters): L1 trains the pose, and only `b` learns from the NLL (pose detached); after that it's the full NLL.
- `b` is in meters and calibrated when `b` ≈ the mean absolute per-coordinate error. Val logs mean b, NLL, Pearson/Spearman(b, |err|)
  and 5-bin calibration (`UncertaintyCalibration` in `utils/utils_stage1.py`); TensorBoard: `val/mean_b_cm`, `val/uncertainty_spearman`.
- Depth maps are precomputed once with `precompute_depth.py` (Depth-Anything-V2-Small, 224², uint16 png, per-frame
  min-max inverse depth) into `<dataroot>/image_takes/aria_214_depth/` (~14 GB for all 227k frames).
  The dataset key `depth_folder` overrides that location; `depth_model` is propagated from `netG` to the egoexo datasets.
- Starting from a baseline checkpoint works (non-strict load: new modules init fresh; the stabilizer is reused only if its shape matches).

**Stage 2**: the stage-1 export adds `"log_b": {frame: 17}` to `{split}_pred_*.json`. Dataset key `stage1_uncertainty: true`
returns `conf` (window × 17, zero on padding). `model.L` stays 58-dim (metrics, baseline and diffusion normalization unchanged).
- `EgoCast_future`: input = `[L, conf]` → `input_dim: 75` (checked at start-up).
- `EgoCast_diffusion`: `conf` is extra per-frame conditioning of the denoiser (`cond_dim` 17, zeros on future frames); `input_dim` stays 58.
- A cache without `log_b` raises an error telling you to delete it (stale-cache guard).

**Configs**: `options/aj_experiments/train_egocast_video_depth_unc.json` (stage 1),
`train_egocast_forecasting_unc.json`, `train_egocast_diffusion_unc.json` (stage 2 on top of it).
All three also set `gt_clean: true` in their train block (§13). The stage-1 config uses the VideoMAE V2-S RGB
backbone (`video_backbone: "videomae_v2_s"`, §14), not EgoVLP.

### How to run

Run from the repo root in the `egocast` conda env (`transformers` is needed only by step 1).
`gpu_ids` in each option json selects the GPUs (it sets `CUDA_VISIBLE_DEVICES`).

**1. Precompute depth maps (once, ~14 GB, ~5–10 min on 4 GPUs)**
```bash
R=/home/jmk445/datasets/egodataset/dataset
for i in 0 1 2 3; do
  python precompute_depth.py --dataroot $R --gpu $i --shard $i --num_shards 4 > depth_$i.log 2>&1 &
done; wait
```
- Output goes to `$R/image_takes/aria_214_depth/<take>/<frame>.png`. Use `--out_folder` for another location
  (absolute path, or relative to `--dataroot`), then set `depth_folder` to the same path in both dataset blocks.
- The script is resumable: rerunning it skips frames that already exist. `--takes <uid> ...` limits it to some takes.
- Check one output: `python -c "from PIL import Image; import numpy as np; a=np.array(Image.open('<png>')); print(a.shape, a.dtype, a.min(), a.max())"`
  should give `(224, 224) uint16`, with values spanning roughly 0–65535.

**2. Train stage 1 (RGB + depth + headset, Laplace-NLL uncertainty)**
```bash
python main_train_egocast.py -opt options/aj_experiments/train_egocast_video_depth_unc.json
```
- Results: `results/EgoCast_Video_Depth_Unc/EgoCast/` (`models/best_G.pth`, `train.log`, `tensorboard/`).
- The test block must keep `dataloader_batch_size: 1`: stage-1 val returns whole takes of different lengths
  (default collate can't stack them), and the val loop indexes `[0]` into the batch.
- Start-up should print `Loading model for video [model_zoo/vit_s_k710_dl_from_giant.pth] (videomae_v2_s)` and a
  `[train] gt_clean: ...` summary line.
- Watch in the log or TensorBoard: `MPJPE`, `nll_loss`, `mean_b_cm`, and the val `uncertainty:` / `calibration` lines.
  The Spearman correlation should rise well above 0, and in each calibration bin mean b should be close to mean |err|.
- Ablations (edit `netG`): `uncertainty: false` gives the original L1 loss; `depth_model: false` drops the depth branch;
  `fusion: "concat"` uses the original MLP fusion; `video_backbone: "spacetimetransformer"` goes back to EgoVLP.
  Remove `gt_clean` from the train block to train on raw labels. To fine-tune from the baseline, set `path.pretrained_netG` to its
  `best_G.pth` (new modules start fresh).
- Evaluate a checkpoint on its own: copy the json, set `path.pretrained_netG` to the checkpoint, then
  `python main_test_egocast.py -opt <json>` (it also logs calibration).

**3. Train stage 2 on top of it** (exports the stage-1 predictions with `log_b` on the first run)
```bash
python main_train_egocast.py -opt options/aj_experiments/train_egocast_forecasting_unc.json   # deterministic, input_dim 75
python main_train_egocast.py -opt options/aj_experiments/train_egocast_diffusion_unc.json     # diffusion, log b as conditioning
```
- `stage1.root` must point to the stage-1 run folder, i.e. the one containing `options/train_*.json` and `models/`.
- Both runs share the predictions cached in `<path.root>/EgoExo/stage1_preds/`. To reuse one run's cache in the other,
  set `stage1.preds_dir`. **After retraining stage 1, delete the cache**: it is keyed only by checkpoint name.
- Stage 2 without uncertainty: remove `stage1_uncertainty` (or set it to false) in both dataset blocks and set
  `input_dim: 58` for `EgoCast_future`.
- Evaluate a checkpoint: `python main_test_forecast.py -opt <test json>`. The test json needs the same
  `stage1_uncertainty`, `input_dim` and `stage1` settings as training.

---

## 6. Stage-1 prediction file: `stage1_preds/val_pred_best_G.json`

### What `stage1_preds` is
`stage1_preds/` is the **cache of stage-1 outputs** — the bridge between the two stages.

- **What it holds:** for every take and every annotated frame of a split, the 17-joint skeleton that the
  stage-1 model (`EgoCast_Video/EgoCast`, `best_G.pth`) *estimated* for that frame from the headset's
  video + Aria position. These are predictions, **not ground truth** — they contain stage 1's errors.
- **Files:** one per split and stage-1 checkpoint: `{split}_pred_{checkpoint}.json`, e.g.
  `train_pred_best_G.json`, `val_pred_best_G.json`.
- **How it's produced:** `prepare_stage1()` → `export_stage1_predictions()` (`utils/utils_stage1.py`) runs
  stage 1 once over full takes in test mode and writes the JSON. If the file exists, it's reused (not rebuilt).
- **How it's consumed:** with `pred_input: true`, `Dataset_EgoExo_forecast` loads it as `skel_in`, converts
  it to the `aria` frame (`to_coord()`), and uses it as the 51 skeleton dims of the forecaster's
  80 × 58 input. GT skeletons are used only as forecasting **targets**.
- **Why it exists:** the forecaster is trained on the same kind of noisy input it will get at test time
  (stage-1 estimates, not perfect GT), and stage 1 doesn't need to run during forecaster training (no grads,
  no video loading per step).
- **Gotcha:** the filename only encodes the checkpoint name, not the run — delete the folder whenever stage 1
  changes, or stale predictions are silently reused.

### The val file
Path: `weights/baseline/results/results_EgoCast_15Frames/EgoExo/stage1_preds/val_pred_best_G.json` (44 MB).
To inspect one take without loading the whole file, read the first few MB and use
`json.JSONDecoder().raw_decode` on the first value (no `ijson` installed).

### Structure
```
{ take_uid: { "take_name": str,
              "body": { frame_id: [[x,y,z] × 17 joints] } } }
```

First take: `002b9ee6-…`, `takes/uniandes_dance_016_42` (dance), **94 frames**.
- Frame IDs (`1406, 1409, 1412, 1418, …, 1706`) are 30 fps video frame numbers; poses are annotated every 3rd
  frame (10 fps). Bigger jumps (1412 → 1418) are frames with no annotation or camera pose.
- Each frame: **17 × 3** positions in **metres**, joint order
  `nose, L/R eye, L/R ear, L/R shoulder, L/R elbow, L/R wrist, L/R hip, L/R knee, L/R ankle`.
  Every joint is predicted, including unannotated ones.

### Coordinate frame
Saved in **stage 1's own frame**: `coord: null` → the **Aria camera frame of that same frame** (origin at the
headset camera). Converted to the first-frame `aria` frame only when the forecasting dataset loads it (`to_coord()`).

Axes inferred from the values (consistent with the Aria RGB camera mounted rotated 90°):
- **x ≈ down the body** — nose 0.04 → hips 0.58 → ankles 1.25 (~1.3 m eye-to-ankle)
- **y ≈ left/right** — left joints ≈ −0.05, right joints ≈ −0.3
- **z ≈ forward depth** — small, body mostly straight below the camera

### Prediction vs GT, frame 1406
GT built from `annotations/ego_pose/val/body/annotation/<uid>.json`, transformed with that frame's Aria
`camera_extrinsics` (world→camera) to match stage 1's frame.

| joint | pred | gt | err [cm] |
|---|---|---|---|
| nose | (0.037, −0.156, 0.014) | (0.035, −0.475, 0.025) | 32.0 |
| left-shoulder | (0.195, −0.002, −0.088) | (0.154, −0.351, −0.138) | 35.5 |
| right-wrist | (0.612, −0.395, −0.065) | (0.318, −1.064, −0.132) | 73.4 |
| left-knee | (0.914, −0.101, −0.059) | (1.013, −0.313, −0.117) | 24.1 |
| right-ear | (0.058, −0.237, −0.110) | *not annotated* | – |

- **MPJPE (absolute): 37.8 cm**
- Mean GT − pred offset: **(−0.03, −0.32, −0.07) m** — whole skeleton shifted ~32 cm along y
- **Translation-aligned MPJPE: 17.1 cm**; **hip-centred MPJPE: 16.8 cm**

→ Body shape/posture roughly right, but placed ~30 cm off sideways relative to the camera. Remaining error is
mostly arms (right wrist stretched far out in GT, y = −1.06 — dance take).

### Caveats
- One frame of one take — don't generalize.
- GT puts the nose ~48 cm from the headset camera, which seems far for a head-mounted camera. Verify that
  camera extrinsics and annotations line up for this take before trusting the numbers.
- If the pattern holds across val (large global offset + moderate pose error), stage-1 uncertainty is mostly
  **where the body is relative to the camera**, not its shape → measure absolute and root-aligned MPJPE
  separately.

---

## 7. What "past window = 80" means in terms of the JSON

The window is **80 consecutive entries of a take's `body` dict** — 80 *annotated* frames, **not** 80
consecutive video frame IDs.

```
index:     0     1     2     3    ...   79  | 80   81  ...  94
frame_id: 1406  1409  1412  1418  ...   …   |  …    …  ...   …
          └──────── past window (80) ───────┘ └ future (15) ┘
                                 anchor = index 79
```

`Dataset_EgoExo_forecast` builds the take's ordered frame list and slices it **by position**:
- **past** = `frames[anchor-79 : anchor+1]` → 80 entries; stage-1 skeletons (this JSON) + Aria poses = input.
- **future** = `frames[anchor+1 : anchor+16]` → next 15 entries; their **GT** skeletons are the targets
  (not from this file).

The anchor slides along the take; at val time every position is used → many overlapping windows per take.

### Real time covered (val file)
Frame IDs step by 3 (10 fps poses from 30 fps video) and sometimes jump where frames are missing.
- 80 entries span **~249 video frames ≈ 8.3 s** (median).
- Max span **18,178 video frames (~10 min)** — some takes have large gaps, so a window can stitch together
  motion from very different moments and the model treats it as continuous. Worth filtering (e.g. reject
  windows whose frame-ID gaps exceed a threshold).
- The 15 future frames ≈ 1.5 s when there are no gaps.

### Short takes are dropped
A take needs ≥ **80 + 15 = 95** entries for even one window (`len(frames) < window + future → skip`).

| val file | |
|---|---|
| takes | 216 (frames per take: min 4, median 99, max 2556) |
| usable (≥ 95 frames) | 181 |
| **dropped** | **35** |
| forecast windows | 20,588 |

- `uniandes_dance_016_42` (the §6 example) has **94 frames** → one short → **not used in forecasting at all**.
- Median take (99 frames) yields only ~5 windows. A smaller `window_size` keeps more takes and adds windows.

---

## 8. The `max_gap` parameter (branch `aj_extentions1`)

`max_gap` is the largest jump between two neighbouring annotated frames that still counts as continuous motion.
A bigger jump is a break in the sequence, and frames on the far side of the break are treated as padding.
Set per dataset (`datasets.train` / `datasets.test`); default `null` = never cut (original behaviour).

### Problem it fixes
Poses are annotated every 3rd video frame, so consecutive frame IDs normally differ by 3
(`1406, 1409, 1412`). Missing annotations make bigger steps (`1412 → 1418` skips one pose). A window is
80 consecutive *entries*, not 80 consecutive video frames, so without a cut one window could join motion
seconds or minutes apart (worst val window ≈ 10 min), and the model treated it as smooth.

### How it works (`Dataset_EgoExo_forecast`, `data/dataset_egoexo.py`)
1. **Split each take into segments.** Take the differences between consecutive frame IDs; every difference
   above `max_gap` starts a new segment (`take['segment']`):
   ```
   frame_ids: 1406 1409 1412 1418 1421 | 2900 2903 2906 ...
   diffs:          3    3    6    3    1479   3    3
   segment:     0    0    0    0    0  |  1    1    1  ...
   ```
   With `max_gap: 15`, the jump of 6 is fine; 1479 starts segment 1.
2. **Only the anchor's segment counts as real** (`real_counts()`):
   - **Past:** window frames from an earlier segment become left padding (`past_mask = 0`).
   - **Future:** frames after the next break become right padding (`future_mask = 0`, `visible = 0`).
3. **Same thresholds still apply:** the anchor is used only if, after cutting, it still has ≥ `min_past` real
   past frames and ≥ `min_future` real future frames.

Example, `max_gap: 15`, anchor 30 entries after a big jump:
```
past window (80):   [ 50 frames from before the jump → PAD | 30 real ]
future (15):        [ 15 real ]     → kept, counted as a padded window
```

### Why 15
Units are **video frames** (30 fps): 15 = 0.5 s = up to 4 missing poses in a row. Val gap distribution:

| gap (video frames) | 3 | 6 | 9 | 12 | 15 | > 15 |
|---|---|---|---|---|---|---|
| count | 36,328 | 819 | 44 | 13 | 6 | **198** |

Almost all steps are the normal 3; short dropouts (6–15) are rare and plausibly the same motion; the 198 larger
jumps are the real breaks. 15 sits at that boundary — a judgment call.

### What it changes
- With `max_gap: 15`, only **9,491 of the original 20,588** val windows stay full; the other ~11k crossed one of
  the 198 large gaps. → "full window" MPJPE in the new run is **not comparable** with the old MPJPE.
- Small gaps (≤ 15) aren't cut, but the model still sees them when `pos_encoding` includes `time`: `dt` holds
  each frame's real time before the anchor, so a skipped pose shows up as a 0.2 s step instead of 0.1 s.

### Tuning
- **Lower** (e.g. 6): stricter continuity; more windows padded, fewer full.
- **Higher** (e.g. 30 or 90): more full windows, more stitched-together motion.
- Since the time encoding handles small gaps, `max_gap` mainly needs to stop the large jumps; anything ~15–30
  should behave similarly (only 19 gaps lie between 6 and 15).

---

## 9. `pos_encoding: "learned+time"` and `time_scale: 10` (branch `aj_extentions1`)

**Not spatial — temporal.** Spatial information is already in the input values: each frame's 58 numbers are
xyz joint positions + camera pose, and each joint always occupies the same slots, so `linear_embedding` knows
which numbers belong to which joint. What was missing is **order**: self-attention treats its inputs as an
unordered set (shuffle the 80 frames → same outputs, shuffled). The original `network_future.py` had no
positional encoding, so attention couldn't tell "1 s ago" from "now".

### `pos_encoding: "learned+time"` — two signals added to each frame's embedding
After `linear_embedding` (58 → 256), each of the 80 tokens gets:

**1. `learned` — which slot in the window**
```python
self.pos_embedding = nn.Parameter(torch.zeros(1, 80, 256))   # one trainable vector per slot
x = x + self.pos_embedding
```
Slot 79 = anchor, slot 0 = oldest. Tells the model "I'm the 5th frame from the end", not how much real time that is.

**2. `time` — seconds before the anchor**
```python
dt = (frame_id - anchor_id) / 30                               # e.g. -8.3 ... 0 s, from the dataset
x = x + Linear(sinusoidal_embedding(dt * time_scale, 256))
```
`dt` is real time, so a missing pose (6-frame step) shows up as 0.2 s instead of 0.1 s. The sinusoidal encoding
turns the number into 256 sin/cos values at different frequencies; a trainable `Linear` maps it to a useful form.

Without gaps the two agree (slot k ↔ (k − 79) × 0.1 s). They differ with small gaps below `max_gap` (only
`time` sees them) and near padding (`learned` still knows a slot's distance from the anchor).

### `time_scale: 10` — the unit of `dt` fed to the sinusoids
The fastest sinusoid has a period of ~6.3 *units*; the rest are slower. `time_scale` sets the unit:

| `time_scale` | 1 unit | fastest period | neighbouring frames (0.1 s apart) |
|---|---|---|---|
| 1 (raw seconds) | 1 s | 6.3 s | phase differs by 0.1 rad → almost indistinguishable |
| **10** | 0.1 s = 1 pose frame | 0.63 s | phase differs by 1 rad → clearly distinguishable |

`10` makes one unit = one pose step at 10 fps, so the encoding resolves individual frames while slower
frequencies still cover the ~8 s window — same scale as the original Transformer (1 unit = 1 token position).

### Pitfall
Padded slots have `dt = 0`, same as the anchor. With `use_mask: true` (pad config) it doesn't matter — attention
ignores padded slots. With `pos_encoding: "time"` and `use_mask: false`, padding would look like extra copies of
"now"; in that combination use masking or add `learned`.

---

## 10. "Positional error baseline (last input pose)" and per-horizon results

The **constant-pose (zero-velocity) baseline**: take the skeleton at the anchor (last observed frame) and predict
it for all 15 future frames. A learned forecaster is only useful if it beats this.

### Where it's computed — `evaluate_forecast()`, `utils/utils_forecast.py`
```python
last_input = model.L[:, -1, :51].reshape(-1, 1, 17, 3)     # anchor frame's skeleton from the input window
err  = model.visible*||gt_position - predicted_position||  # forecaster
base = model.visible*||gt_position - last_input||          # baseline: same pose for every future frame
```
- `model.L[:, -1, :51]` = last frame of the input `cond`, skeleton part only (drops the 7 camera-pose numbers);
  the `1` broadcasts it across all 15 future frames.
- Averaged exactly like the forecaster MPJPE (same windows, same visible mask). Logged as
  `Positional error baseline (last input pose) [cm]`; TensorBoard `val/baseline_MPJPE_cm`; per horizon in
  `MPJPE_baseline_per_frame` (metrics dict only, not in the log line). `visualize_forecast.py` recomputes it as
  `input[anchor]`.
- With `pred_input: true` the last pose is **stage 1's estimate**, so the baseline includes stage-1 error at the
  anchor (present even at t+1) + how far the person moves in 1.5 s. With `pred_input: false` only the motion part.
- Independent of the forecaster's weights → identical at every evaluation.

### Results — `logs/run_forecasting_20261102_1e5.log` (50 evaluations)
| | MPJPE [cm] |
|---|---|
| Forecaster (best → worst) | 16.39 → 17.04 |
| **Baseline (last input pose)** | **14.79** |

**The forecaster never beat the baseline** (~1.6 cm worse) and didn't improve with training
(16.39 at iter 1,000 → 16.59 at 50,000).

Best checkpoint (`best_G.pth`) = **iter 1,000** (first evaluation, never beaten):

| t+1 | t+2 | t+3 | t+4 | t+5 | t+6 | t+7 | t+8 | t+9 | t+10 | t+11 | t+12 | t+13 | t+14 | t+15 | avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16.09 | 16.22 | 16.20 | 16.22 | 16.32 | 16.34 | 16.40 | 16.46 | 16.45 | 16.36 | 16.38 | 16.52 | 16.52 | 16.66 | 16.66 | 16.39 |

- **Worse already at t+1** (16.09 cm) than the baseline's all-horizon average (14.79 cm); the baseline's t+1 must
  be well below that → the forecaster doesn't even reproduce the pose it was given.
- **Nearly flat curve** (+0.57 cm from t+1 to t+15): a good forecaster starts near the last pose and grows with
  horizon; flat suggests roughly the same pose output regardless of input details.
- Likely fixes: predict the **offset from the last input pose** (residual) instead of absolute pose; plus the
  pooling / positional-encoding changes on `aj_extentions1`.
- Baseline per horizon isn't in the log — needs a re-evaluation of the checkpoint to compare horizon by horizon.

---

## 11. Average velocity error (MPJVE)

**Mean Per-Joint Velocity Error**: how wrong the forecast *motion* is, rather than the positions. Logged as
`Average velocity error [cm/s]`; TensorBoard `val/MPJVE_cm_s`.

### How it's computed — `evaluate_forecast()`, `utils/utils_forecast.py`
```python
vel_visible = model.visible[:, 1:] * model.visible[:, :-1]          # joint annotated in both frames
vel_err = ||diff(gt_position) - diff(predicted_position)|| * fps    # per joint, per step
MPJVE = sum(vel_visible * vel_err) / sum(vel_visible)
```
1. `torch.diff` over the future frames → per-joint displacement t+1→t+2 … t+14→t+15 (14 steps), GT and forecast.
2. `× fps` (10) → metres per second.
3. Euclidean distance between GT and predicted velocity vectors, per joint and step.
4. Averaged over joints annotated in both frames of a step; ×100 → cm/s in the log.

### What it adds over MPJPE
- **Constant offset doesn't count:** a forecast 30 cm off but moving exactly right → large MPJPE, **zero** MPJVE.
  Measures dynamics (direction + speed), not location.
- **Jitter and frozen motion do count:** shaky forecasts score high even if positions are close on average; a
  static forecast scores the person's actual speed.
- Starts at t+1→t+2: the jump from the last observed pose to the first forecast frame isn't included.

### For this model
- The constant-pose baseline predicts zero velocity → its MPJVE = mean GT joint speed. **Not logged**, so there's
  no velocity reference yet.
- The best checkpoint's flat MPJPE curve suggests near-static forecasts → its MPJVE should be close to GT speed;
  comparing the two would confirm whether it predicts any motion.
- `logs/run_forecasting_20261102_1e5.log` predates MPJVE, so it isn't in that log.

### Caveat
`× fps` assumes future frames are 0.1 s apart. Missing poses make real steps ≥ 0.2 s → velocity overstated.
`main`: nothing prevents it. `aj_extentions1`: `max_gap: 15` caps steps at 0.5 s; padded future frames are
excluded (`visible = 0`).

---

## 12. Noisy ground truth in the manual annotations (diffusion run, `val_forecast_best_G.json`)

While visualizing the diffusion forecaster (`results/results_EgoCast_15Frames_diffusion`), some takes showed
ground-truth skeletons that are anatomically impossible. They are **real annotations, not placeholders**, and
they come from the Ego-Exo4D labels themselves, not from our pipeline.

![uniandes_dance_002_10, window ending at frame 616](results/results_EgoCast_15Frames_diffusion/EgoExo/forecast_visualizations/val_forecast_best_G/uniandes_dance_002_10/00004_frame616.png)

*`uniandes_dance_002_10`, observed frames 379–616, 3D view at t+1.5 s. Gray = ground truth, blue = forecast,
orange = observed past (stage-1 input). The gray skeleton has limbs over a metre long, while the orange stage-1
poses stay plausible. The MPJPE curve jumps to ~90 cm at t+0.8 s for both forecast and baseline: that spike is
a bad label, not a model failure. (The image lives under `results/`, which is untracked; re-render with
`visualize_forecast.py` if it's missing.)*

### How we got there
1. **Empty forecast JSON.** `visualize_forecast.py` crashed (`need at least one array to concatenate`) because
   `val_forecast.json` had `takes: {}`. Cause: `evaluate_forecast` saved a window only if
   `anchor % save_stride == 0`, but with `min_past: 10`, `test_stride: 5` the val anchors are 9, 14, 19, …
   (all ≡ 4 mod 5), so none matched `save_stride: 10`. Fixed: save a full window when it is ≥ `save_stride`
   frames after the take's last saved one. Visualizer now exits with a clear message on an empty JSON.
2. **Still GIFs.** A take GIF has one frame per saved window; 132 of 168 val takes are ~95–100 frames (window 80 +
   future 15) and hold a single window. Auto take selection now skips single-window takes (`diverse` picks the
   longest take per activity).
3. **"Swirl" instead of a past skeleton.** The 3D view drew the nose path over all 80 observed frames (8 s) plus
   a near-transparent last pose. The input data was fine (17/17 joints, bone-length std 0.5–3.5 cm). Now draws
   the last observed pose solid, 4 earlier poses as ghosts (`PAST_GHOSTS`), head path over 20 frames
   (`PAST_TRAIL`).
4. **Strange ground truth.** With the past fixed, the gray skeleton in dance takes was clearly broken. Checks:
   - **Not a placeholder:** all joints `visible = 1`, no zeros, no `[-1,-1,-1]` fill, no duplicated frames.
   - **Not a loading bug:** bone lengths in the raw file
     `annotations/ego_pose/val/body/annotation/<uid>.json` match the processed GT exactly; the `aria`
     transform is one rigid transform and cannot change bone lengths; `use_pseudo: false` → manual labels.
   - **Labels jump frame to frame:** e.g. eye–ear bones 5 cm → 50 cm between consecutive frames; at frame 601
     nose–right-eye = **3.17 m**, a shoulder–hip bone = 1.19 m.

### Where the noise is (val, 168 takes)
Metric: fraction of a take's frames where any bone is > 15 cm off that take's median length.

| takes | bad-frame fraction |
|---|---|
| median val take | 2% |
| 90th percentile | 10% |
| `uniandes_basketball_004_*`, `cmu_soccer16_2` | 28–45% |
| `uniandes_dance_002_2` / `_10` / `_11` | 81% / 94% / 98% |

`num_views_for_3d` (views used to triangulate each joint) only weakly predicts outliers: in
`uniandes_dance_002_10`, joints with 2 views are outliers 10% of the time vs 2% with 5 views, but most bad
joints still come from ≥ 3 views → not usable as a filter on its own.

### GT vs input — different sources
| visualization | source | field |
|---|---|---|
| ground truth (gray) | manual Ego-Exo4D `annotation3D`, triangulated from exo cameras | `take['gt']` |
| observed past (orange) | stage-1 predictions (`stage1_preds`, `pred_input: true`) | `take['skel_in']` |

Stage 1 was trained on the same annotation folder (train split), so the label noise likely affects both stages.

### Discussion: ETS smoothing vs alternatives
Goal chosen: **a cleaner training signal, with a two-sided smoother.** Implemented in §13 (`utils/utils_gt_clean.py`, `gt_clean` option).

Why plain ETS (exponential smoothing) is a weak fit:
- The noise is **gross outliers** (metre-scale spikes, likely L/R swaps), not Gaussian jitter. A linear smoother
  spreads a spike over neighbouring frames instead of removing it.
- **Causal** smoothing lags: future targets drift toward the past, making both forecaster and hold-pose
  baseline look better than they are and damping real fast motion (dance at 10 fps).
- Takes like `uniandes_dance_002_10` (94% bad frames) have no clean signal to recover.
- Per-coordinate smoothing ignores the kinematic tree (bone lengths still stretch).
- Smoothing the **eval** GT breaks comparability with EgoCast / Ego-Exo4D numbers.

Proposed pipeline (detect first, then smooth):
1. **Detect** per joint: attached-bone length far from the take's median, and/or implausible speed
   (e.g. > 5 m/s); a Hampel filter (rolling median) is the robust counterpart to ETS.
2. **Mask** flagged joints (`visible = 0`): loss and MPJPE already ignore them.
3. **Fill** short gaps by interpolation, then a **two-sided** smoother (Savitzky–Golay, or a Kalman/RTS
   smoother with a robust error model). Two-sided is fine for targets: processed offline, no leakage.
4. **Smooth within segments only** (respect `max_gap` breaks).
5. **Drop** takes that are mostly bad (`uniandes_dance_002_*`).
6. Most principled: fix per-take bone lengths to their median and fit the skeleton (IK / SMPL fitting).
7. Keep eval on raw labels, or report raw and cleaned MPJPE side by side.

Side idea: **Holt's linear-trend ETS per joint as a forecasting baseline** — stronger than hold-last-pose
(which ignores velocity). Diffusion `best_G` currently beats hold-last-pose by ~7 cm (20.6 vs 27.4 cm on the
saved windows); beating Holt would be more convincing.

---

## 13. GT cleaning for training: `utils/utils_gt_clean.py` (branch `aj_extentions3`, ported to `aj_extentions5`)

Implements the plan from §12: a **cleaner training signal with a two-sided smoother**, in one standalone module
used by **both stage 1 and stage 2**. Off unless a dataset block sets `gt_clean`; enabled for the **train** split
only, val/test stay on raw labels so metrics remain comparable.

### Pipeline (per take, raw annotations in world coordinates)
1. **Segments:** a frame-ID jump > `max_gap` (15 video frames) starts a new segment; nothing is filled or
   smoothed across it.
2. **Detect outlier joints:**
   - *Temporal (Hampel):* distance to the joint's centred rolling median (7 frames) >
     max(0.2 m, 4 × 1.4826 × rolling MAD).
   - *Torso anchor:* distance to the torso centre (median of shoulders + hips) off the take's median for that
     joint by > max(0.5 m, 50 %). Catches joints that stay wrong for many frames — the rolling median follows
     them, so the temporal check misses them.
   - *Bone length:* a bone off the take's median length by > max(8 cm, 40 %), unless a torso-anchor outlier
     explains it. Blamed on a joint whose bones (≥ 2) are all off, otherwise on the endpoint with the larger
     temporal residual.
3. **Mask:** outlier joints become unannotated (`visible = 0`); frames with > 6 outliers are masked entirely;
   takes where > 50 % of frames have an outlier are **dropped**.
4. **Fill:** masked joints are linearly interpolated over gaps ≤ 3 frames (only where they were annotated).
5. **Recheck:** bones still off after masking + filling (blame went to the wrong endpoint, or a fill landed next
   to an undetected outlier) mask **both** endpoints — before smoothing, so it can't spread them.
6. **Smooth:** Savitzky–Golay (window 5, order 2) per joint over every run of annotated frames — two-sided,
   no lag. Shorter runs are left as is.

### Why world coordinates, before `translate_poses`
Stage 1 uses `coord: null` (each frame's own camera frame). Smoothing there would mix head motion into the
joint trajectories. Cleaning at the top of `translate_poses` runs on the raw world positions, before any
transform, and every coordinate mode downstream gets the same cleaned labels.

### Hook (`data/dataset_egoexo.py`)
- `Dataset_EgoExo_images` and `Dataset_EgoExo_images_multi`: `self.gt_clean = gt_clean_config(opt.get('gt_clean'))`;
  `translate_poses` calls `clean_annotation()` first; dropped takes come back empty and are filtered out;
  a one-line summary is printed per split.
- `Dataset_EgoExo_forecast` inherits it → stage 2 needs no extra code.
- Masked joints are removed from `annotation3D`, so `parse_skeleton` marks them not visible — loss and MPJPE
  already ignore them.

### Config
```jsonc
"datasets": { "train": { ..., "gt_clean": true } }          // defaults
"datasets": { "train": { ..., "gt_clean": {"hampel_min": 0.25, "drop_take": 0.4} } }  // overrides
```
On `aj_extentions5`, enabled in the train blocks of `options/aj_experiments/train_egocast_video_depth_unc.json`
(stage 1), `train_egocast_forecasting_unc.json` and `train_egocast_diffusion_unc.json` (stage 2). Test blocks stay raw.
On `aj_extentions3/4` it was enabled in `train_egocast_video.json` and `train_egocast_forecasting.json`.

### Results on the raw annotations

| | val | train |
|---|---|---|
| Takes dropped (excluding bouldering, already skipped by the dataset) | 7 (`uniandes_dance_002_*` ×3, `uniandes_basketball_004_23/24`, `utokyo_soccer_8000_43_2/4`) | 23 (mostly `uniandes_dance_002_*`, `uniandes_basketball_004_*`) |
| Bad-frame share before → after, median | 2.0% → 0% | 2.8% → 0% |
| Bad-frame share before → after, 90th percentile | 10.7% → 1.0% | 12.1% → 1.0% |
| Mean bone-length std before → after | 3.75 → 2.12 cm | 3.52 → 2.18 cm |
| Joints flagged as outliers | 1.6% | 1.15% |
| Bones masked by the recheck | 566 | 1,811 |
| Annotated joints kept (kept takes, after filling) | 99.6% | 99.7% |
| Typical shift from smoothing | 1.2 cm | 1.25 cm |

"Bad-frame share" = fraction of a take's frames where some bone is > 15 cm off that take's median length (§12).

End-to-end check on val with `gt_clean: true`: stage-1 dataset keeps 209 / 216 takes (median label change on
`georgiatech_bike_07_10`: 1.04 cm in per-frame camera coordinates); forecasting dataset keeps 175 takes,
no `uniandes_dance_002_*`.

Detector breakdown: the temporal check fires on 0–10 % of frames per take; the bone check is stricter and mostly
flags small face bones (eyes / ears). `utokyo_soccer_8000_43_2` has only 9 frames — too short to use anyway.

### How the defaults were tuned (from the example figures)
- **Torso anchor added:** in `uniandes_basketball_004_49` (example 1) a right ear 4.6 m from the head survived.
  It stays wrong over many frames, so its rolling median moved with it; the bone rule then blamed the right eye
  (both its bones looked off) and the ear was never checked.
- **`center_abs` 0.3 → 0.5 m:** at 0.3 m the torso check flagged raised arms and dropped clean basketball takes
  (frames with an outlier rose from 10 % to 15 %); 0.5 m keeps it to gross errors.
- **Recheck added:** in `fair_bike_06_18` a 72 cm forearm (median 29 cm) survived — the wrist was blamed and
  refilled, but the elbow was the wrong joint.

### Examples: raw vs cleaned (train)
Five noisy train takes the cleaner keeps, one per activity, each at the frame with its worst raw bone. Left: raw
skeleton; middle: after `gt_clean` (× = masked outlier at its raw position, ○ = filled by interpolation, faint
red = the worst raw bone); right: that bone's length over time, raw vs cleaned. 3D views are scaled to the
cleaned pose, so raw outliers may run off the panel.

![uniandes_basketball_004_49](docs/gt_clean/1_uniandes_basketball_004_49_frame1861.png)
*Basketball — right ear annotated 4.6 m from the head (right-eye–right-ear 459 cm vs 15 cm median); the ear is
masked, bad-frame share 32 % → 0 %.*

![nus_cpr_07_2](docs/gt_clean/2_nus_cpr_07_2_frame1629.png)
*Health (CPR) — a one-frame 55 cm nose–right-eye spike; the eye is masked and refilled from its neighbours, the
rest of the trace is only lightly smoothed. 22 % → 0 %.*

![indiana_bike_06_10](docs/gt_clean/3_indiana_bike_06_10_frame2608.png)
*Bike Repair — nose–left-eye up to 84 cm (median 7 cm) over ~0.5 s; the left eye is masked across the whole
burst. 18 % → 0 %.*

![upenn_0714_Cooking_1_5](docs/gt_clean/4_upenn_0714_Cooking_1_5_frame12183.png)
*Cooking — left upper arm 120 cm (median 40 cm) for one frame; the elbow is masked. 23 % → 5 %.*

![upenn_0331_Guitar_4_2](docs/gt_clean/5_upenn_0331_Guitar_4_2_frame3825.png)
*Music — hips annotated ~15 m away (right shoulder–hip 1,528 cm); masked and partly refilled. 16 % → 1 %.*

### Caveats
- **Stale stage-1 cache:** `stage1_preds/` is keyed only by checkpoint name (`best_G`). After retraining stage 1
  on cleaned labels, delete it, or the forecaster silently reuses old predictions.
- Savitzky–Golay assumes evenly spaced frames; small skipped poses (≤ `max_gap`) inside a segment count as one
  normal step. Minor.
- Defaults were set from the label statistics above, not from training runs. The real test: stage-1 run with
  vs without cleaning, both evaluated on raw val.

---

## 14. Stage-1 video backbone: SpaceTimeTransformer or VideoMAE V2-S (branch `aj_extentions4`, ported to `aj_extentions5`)

The stage-1 video model is now chosen in the options file, under `netG`:

```
"video_backbone": "spacetimetransformer"   // default if omitted | "videomae_v2_s"
```

Options files without the key (including old saved stage-1 options that `load_stage1_opt()` reads) fall back to
SpaceTimeTransformer, so existing runs behave as before.

### Code
- `models/video_backbones.py` (new):
  - `define_video_model(opt)` builds the backbone; used by `network.py` and `network_future.py`.
  - `load_video_pretrained(netG, bare_netG, opt)` loads the backbone weights; replaces the EgoVLP loading
    block that was duplicated in `ModelEgoCast.load` and `ModelEgoCastEval.load` (`models/model_egocast.py`).
  - On `aj_extentions5`, `network.py` also uses `VIDEO_FEATURE_DIM` for the RGB width in `feature_dims`, so the
    concat / `TokenFusion` fusion with the depth branch (§5b) works with either backbone.
  - `VideoMAEv2ViT`: VideoMAE V2 ViT-S (embed 384, depth 12, 6 heads, mlp ratio 4, patch 16, tubelet 2,
    fixed sinusoid position embedding, mean pooling + `fc_norm`). Parameter names follow the official
    OpenGVLab code, so official checkpoints load directly (`module.` / `model.` / `encoder.` prefixes stripped,
    `head.*` and decoder keys dropped).
  - `VideoMAEv2Encoder`: wraps the ViT for the EgoCast image window.

### The output does not change for the forecasting module
Both backbones return **B × 768** (`VIDEO_FEATURE_DIM`). For VideoMAE, a `Linear(384→768)` projects the pooled
feature. So the stabilizer (`Linear(768 + embed_dim → 256)`), the stage-1 output (51 dims) and the per-frame
skeletons exported to `stage1_preds/` keep the same shapes.

### VideoMAE input
```
B×21×3×224×224 (window_size+1, ImageNet-normalized)
  → sample 16 frames evenly (video_num_frames)  → B×3×16×224×224
  → Conv3d patch embed (2×16×16) → 8·14·14 = 1568 tokens × 384
  → 12 blocks → mean pool → fc_norm → Linear(384→768) → B×768
```
Shorter windows at test time (the first frames of a take) are resampled to 16 frames the same way.
Images not 224×224 are resized.

### Options (`netG`)
| Key | Default | Meaning |
|---|---|---|
| `video_backbone` | `spacetimetransformer` | `spacetimetransformer` \| `videomae_v2_s` |
| `video_pretrained` | `model_zoo/egovlp.pth` / `model_zoo/vit_s_k710_dl_from_giant.pth` | backbone weights |
| `video_num_frames` | 16 | frames fed to ViT-S (even; pretrained with 16) |
| `video_freeze` | false | freeze the backbone (train only projection + pose transformer + stabilizer) |
| `video_grad_checkpoint` | false | recompute ViT-S block activations in backward to save memory |

On `aj_extentions4` the run used `options/train_egocast_video_videomae.json` (batch 4, lr 1e-5) → `results/EgoCast_Video_VideoMAEv2s`.
On `aj_extentions5`, `train_egocast_video_depth_unc.json` sets `videomae_v2_s` with the same backbone options, but
batch 16 and lr 1e-4, so it is not a like-for-like comparison with that run.

ViT-S replaced the earlier ViT-g backbone: the ViT-g weights are behind a request form, while the distilled ViT-S
weights are a direct download, and ViT-S (~22M params) is far smaller than ViT-g (~1B) and SpaceTimeTransformer (114M).

### Checks
- Checkpoint loader tested on synthetic checkpoints in the official fine-tuned and pre-trained layouts.
- Default EgoVLP loading still works after the refactor.

### To run
1. Download the ViT-S weights into `model_zoo/` (already there on this machine):
   `wget -O model_zoo/vit_s_k710_dl_from_giant.pth https://huggingface.co/OpenGVLab/VideoMAE2/resolve/main/distill/vit_s_k710_dl_from_giant.pth`
2. Train with a config that sets `video_backbone: "videomae_v2_s"`. The log prints how many tensors loaded
   (expect `VideoMAE V2: loaded 160/160 tensors`);
   loading stops with an error if fewer than half match.
3. A new stage 1 means new `stage1_preds/`: point the forecaster's `stage1.root` at the new run.

---

## Open follow-ups
- [ ] Compare forecaster MPJPE vs `MPJPE_baseline` in `logs/run_forecasting_20261102_1e5.log`.
- [ ] Replace flatten + `AdaptiveAvgPool1d` in `network_future.py` with last-token / temporal mean / CLS token.
- [ ] Check which splits stage 1 was trained on (train-time vs val-time input noise mismatch).
- [ ] Decide whether stage 2 should use predicted (not GT) Aria poses as input.
- [ ] Canonicalize quaternion sign (e.g. `w ≥ 0`) before the rotation loss.
- [ ] Clear `stage1_preds/` cache whenever stage 1 changes.
- [ ] Stage-1 confidence: per-joint / per-task val MPJPE + temporal-jitter proxy from the cached JSON.
- [ ] Full-val stage-1 analysis: absolute vs root-aligned MPJPE, per joint and per task.
- [ ] Sanity-check GT nose-to-camera distance (~48 cm in `uniandes_dance_016_42`, frame 1406).
- [x] Laplace-NLL uncertainty head on stage 1, feed confidence into stage 2 (`input_dim: 75`) — implemented, see §5b; needs a full run.
- [ ] Filter / split windows that span large frame-ID gaps (max seen: 18,178 video frames in one window).
- [ ] Try a smaller `window_size` (35 val takes dropped at 80 + 15; median take gives only ~5 windows).
- [ ] Re-evaluate `best_G.pth` to get the baseline MPJPE per horizon (not in the log).
- [ ] Predict the residual from the last input pose instead of the absolute pose.
- [x] Train-split GT noise report (§13, `tools/gt_clean_report.py`).
- [x] GT cleaning for training targets: `utils/utils_gt_clean.py`, `gt_clean` option (§13).
- [x] Drop mostly-bad takes (`drop_take`, §13).
- [ ] Report MPJPE on raw vs cleaned GT side by side.
- [ ] Add Holt (linear-trend ETS) per-joint baseline next to hold-last-pose in `evaluate_forecast`.
- [ ] Train stage 1 with `gt_clean: true` vs without; compare on raw val MPJPE (§13).
- [ ] Delete `stage1_preds/` after retraining stage 1, then retrain the forecaster.
- [ ] VideoMAE V2-S vs SpaceTimeTransformer under the depth + uncertainty stage 1 (§14); match batch / lr to the `aj_extentions4` run for a fair comparison.
- [ ] Stage-1 MPJVE ignores the visibility mask: documented (unfixed) in the `aj_extentions4` notes §15; check whether it applies here too.
