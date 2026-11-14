# EgoCastPlus

**[Project page](https://bcv-uniandes.github.io/egocast-wp/) &bull;
[arXiv](https://arxiv.org/abs/2412.02903)**

<table>
    <tr>
        <td>
            Maria Escobar<sup>1</sup>, Juanita Puentes<sup>1</sup>, Cristhian Forigua<sup>1</sup>, Jordi Pont-Tuset<sup>2</sup>, Kevis-Kokitsi Maninis<sup>2</sup>, Pablo Arbelaez<sup>1</sup>.
            <strong>EgoCast: Forecasting Egocentric Human Pose in the Wild.</strong>
            arXiv, 2025.
        </td>
    </tr>
</table>
<sup>1</sup><em>Universidad de Los Andes</em>, <sup>2</sup><em>Google DeepMind</em>



---
## Overview

EgoCast is a novel framework for full-body pose forecasting. We use visual and proprioceptive cues to accurately predict body motion.


![overview](overviewFig.png) **Our method leverages proprioception and visual streams to estimate 3D human pose.** (Top) For forecasting, we input previous camera poses and 3D full-body pose predictions through a forecasting head to estimate future 3D poses from _t+1_ to _t+n_. (Bottom) Since ground-truth 3D full-body poses are not available in real-case scenarios, we implement a current-frame estimation module that integrates camera poses and visual cues to estimate 3D pose at time _t_.

---
## Getting started

1. **Clone the repository.**
   ```bash
   git clone https://github.com/BCV-Uniandes/EgoCast.git
   ```
2. **Install general dependencies.**

   To set up the environment and install the necessary dependencies, run the following commands:
   ```bash
   cd EgoCast
   conda create -n egocast python=3.11 -y
   conda activate egocast
   pip install .
   ```

3. **Download model checkpoint.**

      We use the [EgoVPL model](https://drive.google.com/file/d/1-cP3Gcg0NGDcMZalgJ_615BQdbFIbcj7/view) from [EgoVPL implementation](https://github.com/showlab/EgoVLP). Please download and put the checkpoint under `model_zoo/`
      
## Dataset & Preparation

We utilize [EgoExo-4D](https://ego-exo4d-data.org/), a large-scale, multi-modal, multi-view video dataset collected across 13 cities worldwide. This dataset serves as a benchmark for egocentric and exocentric human motion analysis.

   For training, our model leverages camera poses and egocentric video data. 

  1. **Data Download**
    
      To download the dataset, follow the instructions provided in the [EgoExo-4D documentation](https://docs.ego-exo4d-data.org/).
    
      To obtain metadata and body pose annotations, run the following command:
    
      ```bash
       egoexo -o dataset --parts annotations --benchmarks egopose --release v2
      ```
    
      To download the downscaled takes (448p resolution) of the egocentric videos, run the following command:
    
      ```bash
       egoexo -o dataset --parts annotations --benchmarks egopose --release v2
      ```
2. **Data Preparation**

   To train our model, the downloaded egocentric video takes must be converted into individual frames. This step extracts frames from the videos and saves them as images for further processing.

   ```bash
   python video2image.py
   ```

## Current-Frame Estimation Module

The Current-Frame Estimation Module predicts the full-body pose at the current timestamp using camera poses and, optionally, egocentric video. This eliminates the reliance on ground-truth body poses at test time, enabling real-world applicability. We offer two training approaches:

### Training

1. **IMU-Based Approach** (Uses only camera poses)
    Train using only IMU (headset pose) data:

    ```bash
   python main_train_egocast.py -opt options/train_egocast_imu.json
   ```

2. **EgoCast Approach** (Uses camera poses and egocentric video)
    Train using both camera pose and visual data:

    ```bash
   python main_train_egocast.py -opt options/train_egocast_video.json
   ```

### Test

1. **IMU-Based Testing** (Uses only camera poses)
    Run the following command to evaluate the IMU-based model:

    ```bash
   python main_test_egocast.py -opt options/test_egocast_imu.json
   ```

2. **EgoCast Testing** (Uses camera poses and egocentric video)
    Run the following command to test the model using both IMU data and video:

    ```bash
   python main_test_multiprocessing.py -opt options/test_egocast_multiprocessing.json
   ```
## Forecasting Module

The Forecasting Module predicts the full-body pose for the next _n_ frames (_t+1_ to _t+n_). Its input is a window of past frames, each holding the 3D pose estimated by a trained Current-Frame Estimation run plus the camera pose for that frame.

### Training

1. **Train a Current-Frame Estimation model** (see above). Its run folder, e.g. `results/EgoCast_Video/EgoCast/`, must contain `options/train_*.json` and `models/`.

2. **Point the forecasting config at that run** in `options/aj_experiments/train_egocast_forecasting.json`:

    ```
    "stage1": {
      "root": "weights/baseline/results/EgoCast_Video/EgoCast",  // current-frame estimation run
      "checkpoint": "best_G.pth"                                  // checkpoint in <root>/models/
    }
    ```

3. **Train:**

    ```bash
   python main_train_egocast.py -opt options/aj_experiments/train_egocast_forecasting.json
   ```

On the first run, the current-frame model is run over every train and val take. Its per-frame predictions are cached in `<path.root>/<task>/stage1_preds/{split}_pred_<checkpoint>.json`, and later runs reuse that file. Delete it to re-export, for example after changing `stage1.checkpoint`.

Each training sample uses `window_size` past frames of [predicted skeleton (17×3) + camera pose (7 with `use_rot`, else 3)] as input. Its targets are the ground-truth skeleton and camera poses of the next `future_frames` frames.

### Options

| Key (under `datasets.train` / `datasets.test`) | Meaning |
|---|---|
| `dataset_type` | `egoexo_forecast` |
| `window_size` | past frames given to the forecaster |
| `future_frames` | frames to forecast; `netG.input_dim` must be 51 + camera-pose size (58 with `use_rot`) |
| `pred_input` | `true`: current-frame model predictions as input; `false`: ground-truth skeletons |
| `coord` | `aria` (first-frame camera), `global`, or `null` (per-frame camera). Current-frame predictions are converted from the coordinates of their own run to this one |
| `norm` (train only) | also compare skeletons relative to the camera position (pose term), on top of the global term (trajectory term) |
| `test_stride` (test only) | evaluate a forecast window ending at every `test_stride`-th frame |
| `fps` (test only) | frame rate of the pose annotations (10 for EgoExo-4D), used for the velocity error |

By default, takes with fewer than `window_size + future_frames` annotated frames are skipped. To keep them with padding, see [NEW Addition](#new-addition-padded-windows-time-gaps-and-sequence-options).

### Validation

Every `checkpoint_test` iterations the training log and TensorBoard report:
- the average MPJPE over all forecast frames;
- MPJPE at each future frame (`val_future_MPJPE_cm/t+k`);
- MPJVE between consecutive forecast frames, and the error of the forecast camera position;
- MPJPE per activity, using the activity names from `takes.json`;
- a baseline that keeps the last input pose fixed for every future frame.

The best checkpoint is saved as `models/best_G.pth`.

### Visualization

1. **Export forecasts.**
   - **During training:** if `datasets.test.save_stride` is set, each validation writes the forecasts of every `save_stride`-th window to `<path.root>/<task>/videos/val_forecast.json`. That file always holds the latest checkpoint's forecasts.
   - **For a specific checkpoint**, best one by default:

    ```bash
   python main_test_forecast.py -opt options/aj_experiments/train_egocast_forecasting.json
   python main_test_forecast.py -opt options/aj_experiments/train_egocast_forecasting.json \
       --checkpoint results/results_EgoCast_15Frames/EgoExo/models/20000_G.pth --save_stride 5
   ```

   This writes `videos/val_forecast_<checkpoint name>.json` and logs the same metrics as validation to `test_forecast.log`. Use `--out` to change the output path.

2. **Render:**

    ```bash
   python visualize_forecast.py --forecast_json results/results_EgoCast_15Frames/EgoExo/videos/val_forecast_best_G.json
   python visualize_forecast.py --select worst --num_takes 3 --stride 2   # 3 highest-error takes, every 2nd window
   python visualize_forecast.py --summary_only
   ```

   Output goes to `<path.root>/<task>/forecast_visualizations/<json name>/`:
   - **`summary/`:**
     - MPJPE vs forecast horizon, and per activity, for the forecast and the last-observed-pose baseline;
     - filmstrips of the best and worst windows (the forecast at several horizons next to the ground truth);
     - `metrics.json`.
   - **`<take_name>/`:** one image per saved window plus a GIF that slides along the take. Each image shows:
     - the ego frame at the last observed frame;
     - a 3D view of the observed past, the forecast at the end of the horizon, the ground truth, and the head paths;
     - a bird's-eye view of the camera trajectory;
     - that window's MPJPE vs horizon.

   Selection flags are the same as in `visualize_results.py` (`--takes`, `--num_takes`, `--select`, `--stride`, `--max_windows`, `--workers`).

## NEW Addition: padded windows, time gaps and sequence options

These changes are on branch `aj_extentions1`. They are all opt-in: with the new keys left out, the forecaster, the dataset, the losses and the metrics behave exactly as before, and existing checkpoints still load.

### Why

With the original setup, the forecaster can only use a window when it has `window_size` past frames and `future_frames` future frames:
- **Short takes are dropped.** At `window_size: 80` and `future_frames: 15`, 35 of the 216 val takes have fewer than 95 annotated frames and are never used. The first 79 frames of every kept take can't be an anchor either.
- **Windows can span large time gaps.** A window is 80 consecutive *annotated* frames, not 80 consecutive video frames. Where annotations are missing, one window can stitch together motion from moments up to ~10 minutes apart, and the model treats it as continuous.
- **The forecaster had no positional encoding**, and it reduced the sequence by flattening all tokens and average-pooling them into 256 values.

### What changed

| File | Change |
|---|---|
| `data/dataset_egoexo.py` (`Dataset_EgoExo_forecast`) | Windows with fewer real frames are padded: the past is left-padded, the future right-padded. Sequences are cut at large frame-id gaps. Each sample also returns `past_mask`, `future_mask`, `dt` and `full`. |
| `models/network_future.py` | Optional positional encoding (window index and/or time to the anchor), new pooling modes, and a learned pad embedding with an attention padding mask. |
| `models/model_egocast.py` (`ModelEgoCastForecast`) | Passes the masks and frame times to the network. The camera position and rotation losses ignore padded future frames (unchanged value when nothing is padded). |
| `utils/utils_forecast.py` | The camera-position error ignores padded frames. MPJPE and the baseline are also reported for full and padded windows separately. Only full windows are saved for `visualize_forecast.py`. |
| `utils/utils_stage1.py` | `stage1.preds_dir` reuses the current-frame predictions cached by another run instead of exporting them again. |
| `options/aj_experiments/train_egocast_forecasting_pad.json` | Example config with everything enabled. |

### Training with padding

```bash
python main_train_egocast.py -opt options/aj_experiments/train_egocast_forecasting_pad.json
python main_test_forecast.py -opt options/aj_experiments/train_egocast_forecasting_pad.json
```

This config writes to `results/results_EgoCast_15Frames_pad`, so it doesn't overwrite the original run. It reads the current-frame predictions from `stage1.preds_dir`, so nothing has to be exported again.

### New options

**Dataset** (under `datasets.train` / `datasets.test`):

| Key | Default | Meaning |
|---|---|---|
| `min_past` | `window_size` | Fewest real past frames (including the anchor) a window needs. Shorter pasts are left-padded. |
| `min_future` | `future_frames` | Fewest real future frames a window needs. Shorter futures are right-padded with `visible = 0`. |
| `max_gap` | `null` (never cut) | Largest jump between consecutive frame ids, in video frames, that still counts as continuous. Past frames before a larger jump and future frames after one are treated as padding. Annotations are every 3 video frames, so `15` allows up to 4 missing poses. |
| `frame_rate` | `30` | Video frame rate of the frame ids, used to compute `dt`. |

**Network** (under `netG`):

| Key | Default | Values |
|---|---|---|
| `pos_encoding` | `"none"` | `"none"`, `"learned"` (learned embedding per window index), `"time"` (sinusoidal encoding of each frame's time before the anchor, then a linear layer), `"learned+time"` |
| `pooling` | `"flatten"` | `"flatten"` (original: flatten all tokens + `AdaptiveAvgPool1d`), `"last"` (anchor token), `"mean"` (mean over real frames), `"cls"` (learned summary token) |
| `use_mask` | `false` | `true`: padded past frames get a learned pad embedding and are ignored by attention |
| `time_scale` | `10` | Multiplies `dt` (seconds) before the time encoding; `10` means units of pose frames at 10 fps |

**Current-frame predictions** (under `stage1`):

| Key | Default | Meaning |
|---|---|---|
| `preds_dir` | `<path.root>/<task>/stage1_preds` | Folder of cached current-frame predictions to read, or to write if they are missing. |

### New sample fields

| Field | Shape | Meaning |
|---|---|---|
| `past_mask` | window | 1 for real past frames, 0 for padding |
| `dt` | window | time of each past frame relative to the anchor, in seconds (≤ 0; 0 on padding) |
| `future_mask` | future | 1 for real future frames, 0 for padding |
| `full` | bool | every past and future frame is real |

Padded `cond`, `gt` and `aria` rows are zeros, and padded future frames have `visible = 0`.

### Validation output

In addition to the existing metrics, the log and TensorBoard report:
- `full windows: N, MPJPE, baseline MPJPE`, plus TensorBoard `val/MPJPE_full_cm` and `val/baseline_MPJPE_full_cm`;
- `padded windows: N, MPJPE, baseline MPJPE`, plus TensorBoard `val/MPJPE_padded_cm` and `val/baseline_MPJPE_padded_cm`.

The overall `MPJPE` (used to pick `best_G.pth`) covers all windows. The saved forecasts JSON records `min_past`, `min_future` and `max_gap` in its `meta`.

### Val set sizes

| Settings | Takes | Windows (full / padded) |
|---|---|---|
| Original (no new keys) | 181 | 20,588 (20,588 / 0) |
| `min_past: 10`, `min_future: 1`, `max_gap: 15` | 214 | 36,041 (9,491 / 26,550) |

### Things to know

- **Results aren't directly comparable with the original run.** With `max_gap: 15`, only 9,491 of the original 20,588 val windows are still full; the other ~11k crossed a gap of more than 0.5 s. To compare with old numbers, evaluate the old checkpoint with the original config.
- **The learned pad embedding only matters with `pooling: "flatten"`.** With the attention mask on and `last`, `mean` or `cls` pooling, nothing reads the padded positions, so the pad embedding gets no gradient. It's harmless either way.
- **Padding adds samples, not information.** Windows with few real past frames have less context, so look at the full and padded errors separately.
- **Training still draws one random anchor per take per epoch**, so short takes are sampled as often as long ones.
- `visualize_forecast.py` only receives full windows, because it slices complete windows out of the take.

## NEW Addition: diffusion inpainting forecaster and best-of-5 MPJPE

These changes are on branch `aj_extentions2`. The diffusion forecaster is a separate model (`"model": "egocast_diffusion"`). The existing forecaster, its configs and its checkpoints are unchanged. It uses the same dataset, padding options and current-frame predictions as the padded run above.

### Why

- The deterministic forecaster never beat the last-observed-pose baseline: its MPJPE was 16.4 cm vs 14.8 cm for the baseline. Its error curve over the horizon was nearly flat, which suggests it outputs roughly the same pose whatever the input.
- The future is uncertain: from the same past, a person can do several things. A generative model can propose several plausible futures, and best-of-K MPJPE measures whether one of them is close to what actually happened.

### How it works

- **Inpainting.** The past window and the future form one sequence of `window_size + future_frames` frames (95), each with 58 numbers (17×3 joints + 7 camera pose). The past frames are known. The future frames are the gap, generated from Gaussian noise.
- **Denoiser** (`models/network_diffusion.py`, `EgoCastDiffusion`). A transformer over the whole sequence. Its input per frame is `[values, observed flag]`: the clean values for past frames and the noisy sample for future frames. It predicts the clean sequence. The diffusion step enters through adaptive layer norm (DiT adaLN-Zero), and every block starts as the identity. Padded past frames get a learned pad token and are ignored by attention.
- **Coordinates.** Positions (joints and camera position) are expressed relative to the camera position at the anchor (last observed frame), so the model predicts motion from where the person is now. Because of the zero-initialized output, an untrained model forecasts "stay at the anchor camera position".
- **Training** (`ModelEgoCastDiffusion` in `models/model_egocast.py`). Each sample gets a random noise level from a cosine schedule with 1000 steps. The loss on the predicted clean future is the same as the deterministic forecaster's: L1 on skeletons, skeletons relative to the camera, and camera pose, ignoring unannotated joints and padded frames.
- **Sampling.** DDIM with 50 steps, 5 forecasts per window, using the EMA weights (`E_decay`). The sampling noise is reset to the same seed at every evaluation, so checkpoints are compared on the same noise.

### What changed

| File | Change |
|---|---|
| `models/network_diffusion.py` (new) | Denoiser network (`EgoCastDiffusion`) and the cosine noise schedule. |
| `models/model_egocast.py` | `ModelEgoCastDiffusion`: normalization, training step, DDIM sampling of K forecasts. Sets `predicted_samples` (B × K × future × 17 × 3) and `predicted_position`. |
| `models/select_model.py` | Registers `model: egocast_diffusion` and `net_type: EgoCast_diffusion`. The denoiser skips the generic `init_weights`. |
| `utils/utils_forecast.py` | Best-of-K MPJPE, overall, per future frame and for full / padded windows. |
| `main_train_egocast.py` | Treats `egocast_diffusion` as forecasting (current-frame predictions, forecast evaluation) and logs best-of-K to wandb. |
| `main_test_forecast.py` | Loads the EMA weights (`<iter>_E.pth`) next to the evaluated `<iter>_G.pth`. New `--test_stride` flag. |
| `options/aj_experiments/train_egocast_diffusion.json` (new) | Example config, copied from the padded config. |

### Training and test

```bash
# train (writes to results/results_EgoCast_15Frames_diffusion)
python main_train_egocast.py -opt options/aj_experiments/train_egocast_diffusion.json

# evaluate the best checkpoint on every val window
python main_test_forecast.py -opt options/aj_experiments/train_egocast_diffusion.json --test_stride 1

# or a specific checkpoint
python main_test_forecast.py -opt options/aj_experiments/train_egocast_diffusion.json --test_stride 1 \
    --checkpoint results/results_EgoCast_15Frames_diffusion/EgoExo/models/20000_G.pth
```

The config reads the cached current-frame predictions from `stage1.preds_dir`, so nothing has to be exported again.

**Validation is slower than for the deterministic forecaster.** Every window needs 5 samples × 50 denoiser passes: about 2.5 s per batch of 64 on an L40S, or ~23 min for all 36,041 val windows. During training, the config therefore evaluates every 5th window (`test_stride: 5`, ~5 min). Run `main_test_forecast.py --test_stride 1` for the full val numbers.

### New options

**Network** (under `netG`):

| Key | Default | Meaning |
|---|---|---|
| `net_type` | — | `"EgoCast_diffusion"` |
| `num_layer`, `embed_dim`, `nhead` | — | Denoiser size (config: 6, 256, 8; 7.4M parameters) |
| `input_dim` | — | Numbers per frame: 51 + camera-pose size (58 with `use_rot`) |
| `dropout` | `0.1` | Dropout in attention and MLP |
| `diffusion_steps` | `1000` | Noise levels for training (cosine schedule) |
| `sampling_steps` | `50` | DDIM steps at test time; fewer is faster |
| `ddim_eta` | `0` | `0`: deterministic DDIM given the initial noise; `1`: DDPM-like stochastic sampling |
| `num_samples` | `5` | Forecasts per window (K in best-of-K) |
| `data_scale` | `1.0` | Anchor-relative positions (meters) are divided by this before diffusion |
| `eval_point` | `"mean"` | Forecast used for MPJPE, MPJVE, the camera error, `best_G.pth` and the saved forecasts: `"mean"` of the K samples, or the first `"sample"` |
| `sample_seed` | `0` | Seed of the sampling noise, reset at every evaluation |

**Training** (under `train`):

| Key | Config | Meaning |
|---|---|---|
| `E_decay` | `0.999` | EMA of the denoiser weights, used for sampling and saved as `<iter>_E.pth` (`0` = off, sample with the raw weights) |

### Best-of-5 MPJPE

For each window, the error of each of the K samples is computed over all future frames and annotated joints, and the sample with the lowest error is kept. These per-window errors are then averaged the same way as MPJPE (per annotated joint).

Reported in:
- the log: `Best-of-5 MPJPE [cm]` with values per future frame, and `best-of-5 MPJPE` on the `full windows` / `padded windows` lines;
- TensorBoard: `val/best_of_5_MPJPE_cm`;
- wandb: `best_of_5_MPJPE`;
- the metrics dict / forecasts JSON `meta.metrics`: `best_of_K_MPJPE`, `best_of_K_MPJPE_per_frame`, `best_of_K_MPJPE_full`, `best_of_K_MPJPE_padded`, `num_samples`.

Models with one forecast (the deterministic forecaster) count as K = 1, so their best-of-5 equals MPJPE. This puts both models in the same table.

### Things to know

- **With `eval_point: "mean"`, MPJPE is the error of the average of the K samples, not of a single sample.** The average can score better than any individual sample, so best-of-5 is not guaranteed to be lower than MPJPE. Use `eval_point: "sample"` for the error of a single forecast.
- **`best_G.pth` is picked on MPJPE**, not best-of-5.
- **Numbers from training (`test_stride: 5`) are on a subset** of the val windows: a close estimate, but not identical to the full evaluation.
- **The saved forecasts JSON holds one forecast per window** (the `eval_point` forecast), so `visualize_forecast.py` works unchanged. The individual samples are not saved.
- **The camera-pose baseline numbers are unchanged:** the last-observed-pose baseline doesn't depend on the model.

## Citations

If you find EgoCast useful for your work please cite:

```
@article{escobar2025egocast,
  author    = {Escobar, Maria and Puentes, Juanita and Forigua, Cristhian and Pont-Tuset, Jordi and Maninis, Kevis-Kokitsi and Arbeláez, Pablo},
  title     = {EgoCast: Forecasting Egocentric Human Pose in the Wild},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  year      = {2025},
}
```
## License and Acknowledgement

This project borrows heavily from [AvatarPoser]([https://github.com/openai/guided-diffusion](https://github.com/eth-siplab/AvatarPoser)), we thank the authors for their contributions to the community.<br>


## Website License
<a rel="license" href="http://creativecommons.org/licenses/by-sa/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-sa/4.0/88x31.png" /></a><br />This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-sa/4.0/">Creative Commons Attribution-ShareAlike 4.0 International License</a>.
