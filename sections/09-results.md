## Best results: CFM_V3 + full pipeline

Stage 1 = CFM_V3, MLP forecaster + A + B + C + GT cleaning, validation MPJPE (cm), stride 1.

<div class="cards">
  <div class="card"><div class="num">19.78 cm</div><div class="lbl">No padding: full-history windows. Repeating the last pose: 23.22 cm</div></div>
  <div class="card"><div class="num">21.68 cm</div><div class="lbl">With padding (final): also partial-history windows. Repeating the last pose: 28.50 cm</div></div>
</div>

**Positional padding** also trains and evaluates windows near the start of a take, where only part of the history
exists (the missing frames are zero-padded and masked). These windows are harder, so the two settings use different
evaluation sets; compare numbers within one setting only. GT cleaning removes noisy ground-truth joints from the
training set only.

### Model ablation (with padding)

| Forecaster | MPJPE (cm) |
|---|---|
| Repeat last pose | 28.50 |
| Diffusion inpainting (as in UniEgoMotion) | 22.49 |
| ★ MLP + A + B + C (ours) | **21.68** |

The MLP forecaster was stronger than diffusion inpainting, and it needs a single forward pass.
