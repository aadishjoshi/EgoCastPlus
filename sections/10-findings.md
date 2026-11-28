## Key findings

<div class="warn">⚠ Draft: content needs revision</div>

1. **Finding why the baseline failed showed us how to fix it.** The re-implemented forecaster was worse than
   standing still (29.69 vs 23.08 cm) because it memorized positions and had no starting point.
2. **Relative input and velocity output fix those two causes.** Each one alone cuts the error by 28%, and both
   already beat standing still.
3. **Augmentation makes the forecaster robust.** Training error goes up while validation error goes down, and with
   A + B it gives our best result: 29.69 → 19.77 cm (−33%).
4. **A stronger visual backbone improves current-pose estimation.** VideoMAE brings stage 1 from 14.42 to
   13.84 cm, below the 14.4 cm reported by EgoCast.
5. **Positional padding makes the pipeline usable from the start of a take.** It also forecasts when only part of the
   history exists, and still stays well ahead of repeating the last pose (21.68 vs 28.50 cm).
6. **Both forecaster designs work well.** The MLP came out slightly ahead of diffusion inpainting (21.68 vs 22.49 cm)
   at a lower computational cost, since it needs only a single forward pass, but both clearly beat repeating the
   last pose (28.50 cm).
