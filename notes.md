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
- [ ] If worthwhile: Laplace-NLL uncertainty head on stage 1, feed confidence into stage 2 (`input_dim: 75`).
- [ ] Filter / split windows that span large frame-ID gaps (max seen: 18,178 video frames in one window).
- [ ] Try a smaller `window_size` (35 val takes dropped at 80 + 15; median take gives only ~5 windows).
