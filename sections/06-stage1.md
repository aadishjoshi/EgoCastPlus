## Stage 1 progress: current-frame estimation

<div class="warn">⚠ Draft: content needs revision</div>

The current-frame module (CFM) estimates the body pose at time *t*. We trained three versions:

| Version | What changed | MPJPE (cm) |
|---|---|---|
| CFM_V1 | first sample run (35k iterations) | 17.50 |
| CFM_V2 | first complete run, EgoVLP backbone | 14.42 |
| ★ CFM_V3 | VideoMAE backbone + two-way smoothing for missing frames | **13.84** |

For reference, the published EgoCast reports 14.4 cm on the Ego-Exo4D body-pose challenge.
