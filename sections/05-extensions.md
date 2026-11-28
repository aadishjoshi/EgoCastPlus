## Our changes to the forecaster

Stage 1 = CFM_V2, no padding. **A** and **C** stop the memorizing (overfitting), **B** stops predicting from scratch.

| | Change | Result |
|---|---|---|
| **A** | Relative input: subtract the last camera position from every input frame | 29.69 → 21.24 cm |
| **B** | Velocity output: predict frame-to-frame steps and add them up | 29.69 → 21.39 cm |
| **C** | Augmentation: random rotation (±180°) and 2 cm noise on the stage-1 input joints | A+B 20.52 → A+B+C 19.77 cm |

All three together: **29.69 → 19.77 cm (−33%)**.

### A. Relative input: how, not where
The same walk is a different set of numbers in every take, so the model memorizes positions. After subtracting
the last camera position, every sample ends at (0, 0, 0), so the model learns the movement itself.
Only the position is shifted; the facing direction is kept (C handles direction).

<figure>
  <img src="assets/relinput_example.png" alt="Head paths of three validation samples before and after relative input">
  <figcaption>Real validation samples from three takes. Left: each take has its own origin. Right: every sample ends at (0, 0, 0).</figcaption>
</figure>

### B. Velocity output: steps, not positions
Before, the network output 15 absolute positions, guessed whole with no starting point. Now it outputs 15 small
steps, and we add them up **starting from the last pose** (copied from the input):
P<sub>k</sub> = last + Δ<sub>1</sub> + … + Δ<sub>k</sub>.

At the start of training the last layer is zero, so every Δ = 0 and the forecast is "stand still" (23.08 cm).
The network only has to learn the movement.

> Next frame: 26.90 → <u>**12.37 cm**</u>. All 15 frames: 29.69 → 21.39 cm.

### C. Augmentation: harder to memorize
Training only, never at evaluation.

- **Rotation:** the whole sample (inputs, targets, camera path) turns around the vertical axis through the last
  camera position. More directions, so the model cannot memorize one walking direction.
- **Noise:** random 2 cm jitter on the past stage-1 joints only. It mimics stage-1 errors, so the forecaster becomes
  robust to input errors instead of trusting its input blindly.

<figure>
  <img src="assets/aug_rot_example.png" alt="A sample before and after random rotation">
  <figcaption>Rotation: the same sample before and after a random turn.</figcaption>
</figure>
<figure>
  <img src="assets/aug_noise_example.png" alt="Stage-1 input joints before and after 2 cm noise" style="max-width: 680px">
  <figcaption>Noise: stage-1 input joints before (grey) and after jitter (blue).</figcaption>
</figure>

**Less overfitting:** training error goes up (5.95 → 8.40 cm) while validation error goes down (20.52 → 19.77 cm).
