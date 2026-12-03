## EgoCast: two-stage pipeline

<figure>
  <img src="assets/pipeline.png" alt="EgoCast pipeline: video frames and headset poses go into current-frame estimation, then a forecasting module">
</figure>

EgoCast takes two streams: the **3D head pose** (position and rotation) from past frames, and the **egocentric RGB
video**.

1. **Stage 1, current-frame estimation (CFM):** estimates the full-body pose at each time step.
2. **Stage 2, forecasting:** pairs those estimated poses with the head poses and forecasts the next 15 frames
   (1.5 s).

The forecaster only sees **estimated** poses from stage 1, never the ground truth, so its input already contains
stage-1 errors.

### What EgoCast misses
- **Trajectory is the weak link.** The paper itself says the trajectory needs refinement: the poses look plausible,
  but the global position drifts (AUC 24.41 cm for EgoCast vs 13.34 cm for an oracle given the true trajectory).
- **Irregular transitions between frames:** each pose is valid, but the root path zigzags instead of moving smoothly.
- **Frozen visual encoder:** EgoVLP is used as a frozen pretrained encoder without fine-tuning; a jointly trained or
  task-specific visual backbone is unexplored.
- **No depth:** EgoVLP is trained on video + text narrations, not on depth.
- **All 15 frames at once:** predicting step by step (autoregressive) is untested.
