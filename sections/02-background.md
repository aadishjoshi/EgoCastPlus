## Background

### Egocentric human motion forecasting
Given the past head motion of a headset wearer and the egocentric video, predict how their whole body will move
next. Real-world forecasting is hard: people do not move in simple, predictable patterns, and unlike controlled
benchmarks, real-life movements are far more varied. Humans rely on **proprioception**, an internal sense of their
own body's position and movement; a headset only gives us the head motion and what the camera sees.

### Dataset: Ego-Exo4D
<figure>
  <img src="assets/egoexo4d.png" alt="Example frames from Ego-Exo4D" style="max-width: 560px">
  <figcaption>Adapted from the Ego-Exo4D dataset (Grauman et al., CVPR 2024).</figcaption>
</figure>

A large-scale multimodal dataset of skilled human activities, recorded at the same time from first-person (ego)
and third-person (exo) cameras.

- Skilled, expert-level tasks (basketball, soccer, dance, cooking, bike repair, music, health)
- 1,286 hours of video (ego + 4-5 exo cameras), 740 camera wearers
- 123 locations in 13 cities and 6 countries, 5,035 takes (2.6 min on average)

### Body representation and metric
We follow EgoCast and use **3D keypoints**: 17 body joints (COCO layout), each an (x, y, z) position, no body model.
(UniEgoMotion instead uses the SMPL-X body mesh.)

Popular metrics for this task:

| Metric | Full name | What it measures |
|---|---|---|
| **MPJPE** | Mean Per Joint Position Error | average distance between predicted and ground-truth joints, over all joints and frames (no alignment) |
| **MPJVE** | Mean Per Joint Velocity Error | the same for joint velocities (frame-to-frame movement) |
| FID | Fréchet Inception Distance | how realistic generated motions are as a whole; only for generative models |
| AUC | Area Under Curve | area under the MPJPE-vs-time curve; EgoCast reports it |

We report **MPJPE in cm** (lower is better).

### Papers we built on

| Paper | Body representation |
|---|---|
| **EgoCast**: M. Escobar, J. Puentes, C. Forigua, J. Pont-Tuset, K.-K. Maninis, P. Arbelaez. *EgoCast: Forecasting Egocentric Human Pose in the Wild.* 2024. [arXiv:2412.02903](https://doi.org/10.48550/arXiv.2412.02903) | 3D keypoints |
| **UniEgoMotion**: C. Patel, H. Nakamura, Y. Kyuragi, K. Kozuka, J.C. Niebles, E. Adeli. *UniEgoMotion: A Unified Model for Egocentric Motion Reconstruction, Forecasting, and Generation.* 2025. [arXiv:2508.01126](https://doi.org/10.48550/arXiv.2508.01126) | SMPL-X |
