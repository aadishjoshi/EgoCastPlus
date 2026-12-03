## Our changes to the forecaster

Stage 1 = CFM_V2, no padding. **A** and **C** stop the memorizing (overfitting), **B** stops predicting from scratch.

| | Change | Result |
|---|---|---|
| **A** | Relative input: subtract the last camera position from every input frame, so the current head is at (0, 0, 0) | 29.69 → 21.24 cm |
| **B** | Velocity output: predict how far each joint moves per frame and add the moves up from the last pose | 29.69 → 21.39 cm |
| **C** | Augmentation: random rotation (±180°) and 2 cm noise on the stage-1 input joints | A+B 20.52 → A+B+C 19.77 cm |

All three together: **29.69 → 19.77 cm (−33%)**.

### How A, B, C fit together
One forecast, step by step (A and B always, C in training only). Example: the head moves 0.1 m per frame along x.

1. **Input:** the past 8 s of stage-1 poses and head-camera poses (head x: 5.0 → 5.1 → 5.2 m).
2. **C, augmentation (training only):** a random turn around the vertical axis and 2 cm noise on the joints.
3. **A, relative input:** subtract the last camera position, so the current head is at (0, 0, 0) (x: −0.2 → −0.1 → 0).
4. **Network** (Transformer encoder + MLP head) predicts **15 small steps (velocity)**: how far each joint moves per
   frame (x, y, z), starting at 0 (here Δ = +0.1 m).
5. **B, add up from the last pose:** P<sub>k</sub> = last pose + Δ<sub>1</sub> + … + Δ<sub>k</sub>, back in the
   original coordinates (5.3 → 5.4 → … m).

The network only sees positions around zero, but steps don't depend on where you start. Adding them to the real last
pose gives the forecast.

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

> Next frame (t+1, 0.1 s ahead): 26.90 → <u>**12.37 cm**</u> (standing still: 12.48 cm). All 15 frames: 29.69 → 21.39 cm.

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
