## Baseline: what we started from

Stage 1 = CFM_V2, no padding.

The authors did not release trained models, so we rebuilt EgoCast from their public repository. Our first full run
is the baseline: stage 2 forecasts 15 frames (1.5 s) as absolute positions.

<div class="cards">
  <div class="card"><div class="num">29.69 cm</div><div class="lbl">EgoCast forecaster (our baseline)</div></div>
  <div class="card"><div class="num">23.08 cm</div><div class="lbl">Just repeating the last input pose</div></div>
</div>

**Sign of overfitting:** training error 7.75 cm vs validation error 29.69 cm. It memorizes where people stand
instead of learning how they move.

The baseline is **worse than standing still**, for two reasons:

1. it memorizes positions (overfitting), and
2. it must predict absolute positions from scratch, with no starting point, so even the next frame (0.1 s ahead) is 26.90 cm off.

Our changes fix both.

<small>Training error: L1 loss averaged over the last 5k iterations. Validation error: MPJPE.</small>
