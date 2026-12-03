## Stage 1: current-frame estimation (CFM)

The current-frame module (CFM) estimates the full-body pose at time *t* from the egocentric video and the head poses.
Using the headset IMU alone gave 20.27 cm and the model overfit. Our first full run with IMU + egocentric RGB images
is the stage-1 baseline, CFM_V2.

| Version | What changed | MPJPE (cm) |
|---|---|---|
| CFM_V1 | headset IMU only | 20.27 |
| CFM_V2 | IMU + egocentric RGB (EgoVLP backbone): stage-1 baseline | 14.42 |
| ★ CFM_V3 | VideoMAEV2 backbone + GT cleanup + two-way smoothing for missing frames | **13.84** |
| CFM_V4 | V3 + depth maps, fused with transformer attention | 15.21 |
| CFM_V5 | V3 + depth maps, fused by simple concatenation | 14.56 |

### Better backbone and cleaner ground truth (CFM_V3)
- **Better backbone:** EgoVLP replaced with VideoMAEV2.
- **GT cleanup + better missing-frame augmentation** (two-way smoothing).

<figure>
  <img src="assets/gt_clean.png" alt="One annotated frame before and after GT cleanup, with the nose to right-eye length over time">
  <figcaption>Health (CPR): a one-frame 55 cm nose–right-eye spike. The eye is masked and refilled from its
  neighbours; the rest of the trace is only lightly smoothed. Bad-frame share 22% → 0%.</figcaption>
</figure>

### Depth maps (CFM_V4, CFM_V5)
VideoMAEV2 is not trained on depth, so we extracted depth maps with Depth Anything V2 (small). The model did not
improve over CFM_V3:

- **CFM_V4, depth + transformer-attention fusion:** our interpretation is that depth competes with the video
  features, which lowers accuracy.
- **CFM_V5, depth + concatenation:** a simple concat instead of attention.

<figure>
  <div style="display:flex; gap:8px; justify-content:center">
    <img src="assets/depth_map.png" alt="Depth map of an ego frame" style="width: 260px">
    <img src="assets/depth_rgb.png" alt="The ego RGB frame" style="width: 260px">
  </div>
  <figcaption>Depth map from Depth Anything V2 (left) and the ego frame it comes from (right).</figcaption>
</figure>

### Model ablation: confidence-aware regression
The CFM predicts **3 hypotheses** (3 skeletons, 17 joints × xyz) with a pose head, and a score head gives each one a
probability (p1, p2, p3). The output is the hypothesis with the highest score.

<figure>
  <img src="assets/cfm_multi_hypothesis.png" alt="Aria head trajectory and RGB clip go through a transformer encoder and VideoMAE-v2-S, concat fusion, then a pose head with 3 skeletons and a score head" style="max-width: 640px">
  <figcaption>Aria head trajectory → Transformer encoder (256-d); RGB clip (16 frames) → VideoMAE-v2-S, fine-tuned
  (768-d); concat fusion → pose head (3 skeletons) and score head (p1, p2, p3).</figcaption>
</figure>

- **Winner-takes-all loss:** L<sub>WTA</sub> = w<sup>(1)</sup>e<sup>(1)</sup> + w<sup>(2)</sup>e<sup>(2)</sup> +
  w<sup>(3)</sup>e<sup>(3)</sup>. The closest hypothesis gets weight 0.95; ε = 0.05 is split over the two others.
- **Score loss:** cross-entropy of the score head against the winner.
- **Total:** L<sub>total</sub> = L<sub>WTA</sub> + λ · L<sub>score</sub>.

| Example | H1 | H2 | H3 | |
|---|---|---|---|---|
| L1 error e | 0.152 m | 0.148 m | 0.121 m | H3 is closest |
| softmax p | 0.7 | 0.2 | 0.1 | |
| target y | 0 | 0 | 1 | one-hot of argmin e |
| WTA weight w | 0.025 | 0.025 | 0.95 | ε = 0.05 split over the 2 losers |

| Hypotheses MPJPE (50k iterations) | cm |
|---|---|
| Top-1 | 13.8 |
| Best-of-K (oracle) | 13.38 |
| Score-weighted mean | 13.77 |
