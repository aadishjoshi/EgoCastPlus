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

**MPJPE** (mean per-joint position error) is the average distance between predicted and ground-truth joints over
all joints and forecast frames, in cm. **MPJVE** does the same for joint velocities.

### Papers we built on

<div class="warn">⚠ Draft: content needs revision</div>

| | EgoCast (Escobar et al., 2024) | UniEgoMotion (Patel et al., 2025) |
|---|---|---|
| Body representation | 3D keypoints | SMPL-X |
| Role for us | our baseline and pipeline | idea for the diffusion-inpainting forecaster |
