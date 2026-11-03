# EgoCast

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

Takes with fewer than `window_size + future_frames` annotated frames are skipped.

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
