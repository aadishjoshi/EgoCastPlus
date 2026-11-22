# Forecasting extensions (branch `jh_extentions1`)

## 1. Starting point: baseline worse than doing nothing

| | MPJPE | t+1 | t+15 | MPJVE (cm/s) |
|---|---|---|---|---|
| Forecasting baseline | 29.69 | 26.90 | 33.75 | 74.39 |
| Last input pose (no learning) | **23.08** | **12.48** | **31.60** | 68.69 |

- **Misses even the next frame:** 26.90 cm off at t+1 (0.1 s ahead). Last input pose: 12.48 cm, so more than 2× worse. Wrong near future → wrong far future.
- **Stuck above last input pose:** val stops improving after ~30k iters (around 30 cm) and never gets below 23.08.

| Val MPJPE at iter | 1k | 5k | 10k | 20k | 30k | 40k | 50k |
|---|---|---|---|---|---|---|---|
| Baseline | 66.03 | 39.15 | 35.58 | 32.83 | 30.44 | 31.25 | 30.68 |

## 2. Changes

- All three are config options, off by default(All off = original baseline).

### A. Relative input (`netG.rel_input`)

**Goal:** stop memorizing where the person stands.

Example: same walk at two places in the room. Positions measured from the camera at the start of the take.

| | Input positions | Input after the change |
|---|---|---|
| Near the start | 5.0 → 5.1 → 5.2 | −0.2 → −0.1 → 0 |
| 15 m further away | 20.0 → 20.1 → 20.2 | −0.2 → −0.1 → 0 |

- **Before:** two unrelated number sequences, memorized separately. Unseen position → fails.
- **After:** same input for both. Learns "0.1 forward per frame" once, works anywhere.

**Implementation:** subtract the last observed head (camera) position from all 80 past frames. Shifts the 17 joints + camera position, not the camera rotation.

**As-is:** inherits `ModelEgoCast.netG_forward`. Absolute aria-coordinate positions in and out.

```python
# models/model_egocast.py, ModelEgoCast.netG_forward
self.E_global_orientation = self.netG(self.L)
```

**To-be:** `ModelEgoCastForecast.netG_forward`

```python
last = self.L[:, -1]                                  # last observed skeleton + camera
shift = self.L.new_zeros(B, D)
if rel_input:
    shift[:, :54] = last[:, 51:54].repeat(1, 18)      # 17 joints + camera position
out = self.netG(self.L - shift[:, None]).reshape(B, self.gt.shape[1], -1)
...
else:                                                 # A only: add the shift back -> absolute positions
    position = out[..., :54] + shift[:, None, :54]
    rotation = out[..., 54:]
```

### B. Velocity output (`netG.velocity`)

**Goal:** get the near future right, starting from the last observed pose.

- Predict "how far will it move in 0.1 s?" instead of "where will it be?", then add to the last position.
- **Before:** "Position at t+1?" → "4.9 m". Absolute number built from scratch, easy to get wrong.
- **After:** "Movement in 0.1 s?" → "+0.1 m" → 5.2 + 0.1 = 5.3 m.
- Later frames: movements summed up (cumulative sum).

```
t+1: 5.2 + 0.1             = 5.3 m
t+2: 5.2 + 0.1 + 0.1       = 5.4 m
t+3: 5.2 + 0.1 + 0.1 + 0.1 = 5.5 m
```

- +0.1 m is not a constant. Predicted per joint, axis (x, y, z), and frame.

**As-is:** network output used directly as future positions.

```python
# models/model_egocast.py, ModelEgoCast.netG_forward
self.E_global_orientation = self.netG(self.L)          # 15 frames x (17 joints + camera) positions
```

**To-be:** output read as per-frame movements, integrated from the last observed pose.

```python
# models/model_egocast.py, ModelEgoCastForecast.netG_forward
if velocity:
    position = last[:, None, :54] + torch.cumsum(out[..., :54], dim=1)   # joints + camera position
    rotation = last[:, None, 54:] + out[..., 54:]                        # residual on the last rotation

# ModelEgoCastForecast.__init__: the last layer starts at zero,
# so training starts from the last input pose (23.08 cm) instead of a random guess
nn.init.zeros_(last_layer.weight); nn.init.zeros_(last_layer.bias)
```

### C. Data augmentation (`datasets.train.aug_rot`, `aug_noise`)

**Goal:** further reduce overfitting. Training only, never at evaluation.

- **Rotation (`aug_rot`)**
  - Whole sample rotated by a random angle around the vertical axis, centered on the last camera position.
  - Past/future skeletons, camera positions, and camera orientations all rotate together.
  - Teaches "walking is walking, whichever way you face".
  - Vertical axis computed per take: up is +z in world coordinates, but in aria coordinates it depends on the head tilt in the first frame.
- **Noise (`aug_noise: 0.02`, in m → 2 cm)**
  - Stage-1 joint estimates are off by ~14 cm on average, and the forecasting model takes them as input.
  - So the model should cope with slightly wrong input: during training, Gaussian noise (std 2 cm) is added to the past stage-1 skeletons, resampled every time a sample is drawn.
  - Also stops the model from memorizing exact input values.
  - 2 cm is much smaller than the real stage-1 error (14 cm). Applied together with rotation, so the effect of noise alone was not measured.

**As-is:** raw window for every training sample.

```python
# data/dataset_egoexo.py, Dataset_EgoExo_forecast.__getitem__
condition = torch.cat([take['skel_in'][past].reshape(self.window, -1), take['aria'][past]], dim=1)
return {'cond': condition, 'gt': take['gt'][future], 'aria': take['aria'][future], ...}
```

**To-be:** training samples go through `augment`. Val unchanged.

```python
# options/jinhee_experiments/train_egocast_forecasting_velocity_aug.json (datasets.train)
"aug_rot": true, "aug_noise": 0.02                     # 0.02 m = 2 cm

# data/dataset_egoexo.py, Dataset_EgoExo_forecast.__init__: read from the config, train split only
self.aug_rot = bool(opt.get('aug_rot')) and self.split == "train"
self.aug_noise = (opt.get('aug_noise') or 0) if self.split == "train" else 0

# data/dataset_egoexo.py, Dataset_EgoExo_forecast.__getitem__
if self.aug_rot or self.aug_noise:                     # both are forced off outside the train split
    skel_in, gt, aria_past, aria_future = self.augment(take, past, future, anchor)
else:
    skel_in, gt = take['skel_in'][past], take['gt'][future]
    aria_past, aria_future = take['aria'][past], take['aria'][future]
condition = torch.cat([skel_in.reshape(self.window, -1), aria_past], dim=1)
return {'cond': condition, 'gt': gt, 'aria': aria_future, ...}

# Dataset_EgoExo_forecast.augment
if self.aug_rot:
    rot = R.from_rotvec(random.uniform(-np.pi, np.pi)*take['up'].numpy())
    R_up, q_up = torch.Tensor(rot.as_matrix()), torch.Tensor(rot.as_quat())
    center = take['aria'][anchor, :3]                  # last observed camera position
    turn = lambda p: (p - center) @ R_up.T + center
    skel_in, gt = turn(skel_in), turn(gt)
    for aria in (aria_past, aria_future):
        aria[:, :3] = turn(aria[:, :3])
        aria[:, 3:7] = self.quat_mul(q_up, aria[:, 3:7])   # rotate the camera orientation too
if self.aug_noise:
    # standard normal noise x 0.02 -> std 2 cm
    skel_in = skel_in + self.aug_noise*torch.randn_like(skel_in)   # added to the joints (skel_in) only
    # aria_past (input camera), gt (target joints), aria_future (target camera) are left unchanged
```

**Before / after examples**
- One real val sample (Basketball), drawn by calling the training code's `augment` directly.
- Figure script: `python visualize_augmentation.py -opt <config>`

![aug_rot example](figures/aug_rot_example.png)

- **aug_rot:** the whole sample (input pose, target pose, head path, camera orientation) rotates by the same angle around the vertical axis through the last camera position (★). −94° in this example.
- Distance between the t and t+15 poses (mean 90.31 cm) and joint heights are identical before and after → same motion, only the facing direction changes.

![aug_noise example](figures/aug_noise_example.png)

- **aug_noise:** std 2 cm noise per x, y, z on the input (stage-1) joints only. Joints move 2.6 cm on average in this example.
- Camera input and targets (future joints, future camera) are unchanged (checked in code).

## 3. Results

| A: rel. input | B: vel. output | C: augmentation | MPJPE | t+1 | t+15 | MPJVE | Best iter |
|:-:|:-:|:-:|---|---|---|---|---|
| | | | 29.69 | 26.90 | 33.75 | 74.39 | 36k |
| ✓ | | | 21.24 | 14.54 | 27.12 | 70.58 | 31k |
| | ✓ | | 21.39 | 12.37 | 28.63 | 67.64 | 5k |
| | | ✓ | 27.12 | 23.46 | 31.62 | 72.96 | 45k |
| ✓ | ✓ | | 20.52 | 12.27 | 27.51 | 67.88 | 47k |
| ✓ | ✓ | ✓ | **19.77** | **12.16** | **26.45** | **66.85** | 37k |
| *Last input pose (no learning)* | | | 23.08 | 12.48 | 31.60 | 68.69 | – |

- A+C and B+C: not run.

Val MPJPE during training:

| Val MPJPE at iter | 1k | 5k | 10k | 20k | 30k | 40k | 50k |
|---|---|---|---|---|---|---|---|
| Baseline | 66.03 | 39.15 | 35.58 | 32.83 | 30.44 | 31.25 | 30.68 |
| Baseline + C | 55.78 | 36.99 | 33.86 | 30.52 | 28.74 | 29.42 | 29.84 |
| A | 26.26 | 22.58 | 22.55 | 21.67 | 21.31 | 21.35 | 21.27 |
| B | 21.42 | **21.39** | 22.04 | 22.47 | 22.51 | 22.62 | 22.55 |
| A+B | 20.91 | 20.80 | 20.82 | 20.74 | 20.68 | 20.59 | 20.57 |
| A+B+C | 20.91 | 20.19 | 19.97 | 19.83 | 20.00 | 19.91 | 19.81 |

- Bold: B's best (5k). With B only, val goes back up afterwards → overfitting.

![Ablation](figures/fig2_ablation.png)

![2x2 tables](figures/fig3_2x2_tables.png)

**What each change does**
- **A, B each help a lot alone:** −8 cm or more each. However, combined only −9.2 cm, not −16. Likely because both address the same problem: outputting memorized absolute positions.
- **Different ways of fixing it**
  - A: stable training. Val flat after its best, no rise (21.24 at 31k, 21.27 at 50k).
  - B: accurate near future (t+1 12.37 cm). Overfits alone: best at 5k, then val gets worse up to 22.55 cm by 50k.
  - Together: both benefits. Val improves steadily, never goes back up.
- **C helps both:** baseline −2.57, A+B −0.75 cm, lower val at almost every checkpoint.
- **Reproducible**
  - Seed 42: A+B 20.44, A+B+C 19.80. Within 0.1 cm of seed 1234.
  - 50k checkpoint instead of best: A+B+C differs by 0.04 cm.

![Error per future frame](figures/fig1_error_per_future_frame.png)

- The two grey dashed lines are no-learning references.
  - **Last input pose:** last input pose copied to all 15 future frames. Computed by the original evaluation code.
  - **Constant velocity:** not in the original code, computed separately (`python main_test_baselines.py -opt <config>`). Per joint, average velocity over the last 10 input frames v = (pos_t − pos_{t−10}) / 10, then prediction at t+k = pos_t + k·v. Same val windows and joints as the model evaluation.

## 4. Per task

| Task | Last input pose | Baseline | A+B+C |
|---|---|---|---|
| Health | 6.71 | 9.36 | 6.63 |
| Music | 12.35 | 14.16 | 12.27 |
| Cooking | 12.32 | 21.35 | 12.48 |
| Bike Repair | 15.61 | 30.12 | 15.55 |
| Dance | 37.85 | 40.47 | 35.30 |
| Basketball | 53.55 | 64.17 | **33.99** |
| Soccer | 85.62 | 81.24 | **61.23** |

![Per task](figures/fig4_per_task.png)

- **Slow tasks (Health, Music, Cooking, Bike Repair):** within 0.2 cm of last input pose. Barely any motion in 1.5 s, little to predict.
- **Fast tasks:** real gains on Basketball (−19.6 cm vs. last input pose) and Soccer (−24.4 cm). Soccer still hardest at 61 cm.

### Forecast GIFs (`visualize_forecast.py`)

- A+B+C (final model), one take per task, picked for having many windows. The table also lists the baseline model's MPJPE on the same takes.
- One GIF frame = one saved forecast window (every 10th frame), up to 40 frames.
  - Left: ego frame at the last observed frame
  - Middle: 3D pose at t+1.5 s. Grey = ground truth, blue = forecast, orange = observed past
  - Top right: camera (head) trajectory. Bottom right: error vs horizon for this window
- **Note:** "baseline" (orange) inside the GIFs is the **last input pose**, not the baseline model.
- No Soccer GIF: all Soccer val takes are short (1 window each).

![A+B+C, Basketball](figures/gifs/unc_basketball_02-24-23_01_16.gif)

| Task | Take | A+B+C GIF | MPJPE: baseline model → A+B+C (last input pose) |
|---|---|---|---|
| Health | georgiatech_covid_02_4 | [GIF](figures/gifs/georgiatech_covid_02_4.gif) | 8.2 → 6.2 (6.4) |
| Cooking | sfu_cooking_007_7 | [GIF](figures/gifs/sfu_cooking_007_7.gif) | 15.1 → 12.5 (12.4) |
| Bike Repair | georgiatech_bike_07_4 | [GIF](figures/gifs/georgiatech_bike_07_4.gif) | 20.8 → 15.3 (15.5) |
| Music | indiana_music_04_4 | [GIF](figures/gifs/indiana_music_04_4.gif) | 23.0 → 20.2 (20.1) |
| Basketball | unc_basketball_02-24-23_01_16 | [GIF](figures/gifs/unc_basketball_02-24-23_01_16.gif) | 28.8 → 24.2 (27.2) |
| Dance | uniandes_dance_002_10 | [GIF](figures/gifs/uniandes_dance_002_10.gif) | 46.6 → 44.2 (48.1) |

- Per-take MPJPE is over the GIF windows (every 10th frame), so it differs slightly from the full val numbers.
- To redo: run `python main_test_forecast.py -opt <config>` to write the forecasts (`<results folder>/EgoExo/videos/val_forecast_best_G.json`), then

```bash
python visualize_forecast.py --forecast_json results/jh_forecast_velocity_aug/EgoExo/videos/val_forecast_best_G.json \
    --image_root <dataset>/image_takes/aria_214 --takes unc_basketball_02-24-23_01_16 --max_windows 40
```

## 5. Limitations

- **Velocity error barely improves**
  - Overall MPJVE 66.85 cm/s vs. 68.69 for last input pose (no motion). Only 3% better.
  - Per task: on the slow tasks and Dance, same as last input pose (< 1% difference) → hardly predicts any motion.
  - Motion is actually predicted only on Basketball (−11.5%) and Soccer (−3.9%).
  - Soccer's MPJVE (~300 cm/s) is far larger than the other tasks and pulls the overall average up.
  - Positions good, but movements predicted small and cautious. Likely because with an uncertain future (player goes left or right?), staying near the current pose minimizes average error.

| MPJVE per task (cm/s) | Last input pose | Baseline | A+B | A+B+C | A+B+C vs. last input pose |
|---|---|---|---|---|---|
| Health | 27.63 | 30.33 | 27.64 | 27.64 | 0% |
| Music | 36.22 | 38.96 | 36.50 | 36.36 | +0.4% |
| Bike Repair | 41.34 | 55.08 | 41.61 | 41.48 | +0.3% |
| Cooking | 46.24 | 58.20 | 46.69 | 46.56 | +0.7% |
| Dance | 143.12 | 146.74 | 144.31 | 142.45 | −0.5% |
| Basketball | 104.27 | 104.15 | 96.22 | **92.31** | **−11.5%** |
| Soccer | 304.16 | 304.84 | 300.47 | **292.32** | **−3.9%** |
| Overall | 68.69 | 74.39 | 67.88 | 66.85 | −2.7% |

## 6. How to run it yourself

**1. Get the branch**

```bash
git fetch
git checkout jh_extentions1
```

**2. Pick a config** (`options/jinhee_experiments/`)

| Experiment | Config | Results folder (`path.root`) |
|---|---|---|
| A only | `train_egocast_forecasting_relinput.json` | `results/jh_forecast_relinput` |
| B only | `train_egocast_forecasting_velonly.json` | `results/jh_forecast_velonly` |
| C only | `train_egocast_forecasting_baseline_aug.json` | `results/jh_forecast_baseline_aug` |
| A+B | `train_egocast_forecasting_velocity.json` | `results/jh_forecast_velocity` |
| A+B+C | `train_egocast_forecasting_velocity_aug.json` | `results/jh_forecast_velocity_aug` |
| Seed 42 | `train_egocast_forecasting_velocity_seed42.json`, `..._velocity_aug_seed42.json` | `..._seed42` |

- Baseline: your existing `options/aj_experiments/train_egocast_forecasting.json`.

**3. Edit the config for your machine**
- `datasets.train.dataroot`, `datasets.test.dataroot`: your dataset path
- `gpu_ids`: your GPU ids (currently `[0]`)

**4. Train**

```bash
python main_train_egocast.py -opt options/jinhee_experiments/train_egocast_forecasting_velocity_aug.json
```

- 50k iters, ~1.5–1.75 h on one GPU (my PC).
- Output: `<path.root>/EgoExo/train.log`, model: `<path.root>/EgoExo/models/best_G.pth`
- My logs to compare with: `logs/run_forecasting_*_2026111[34].log`

**5. Evaluate only (no training)**

```bash
python main_test_forecast.py -opt <config>      # val evaluation of best_G.pth
python main_test_baselines.py -opt <config>     # last input pose, constant velocity (no model needed)
```
