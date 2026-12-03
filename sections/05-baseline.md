## Forecast baseline: what we started from

Stage 1 = CFM_V2, no padding.

The authors did not release trained models, so we rebuilt EgoCast from their public repository. Our first full run
is the baseline: stage 2 forecasts 15 frames (1.5 s) as absolute positions.

<div class="cards">
  <div class="card"><div class="num">29.69 cm</div><div class="lbl">EgoCast forecaster (our baseline)</div></div>
  <div class="card"><div class="num">23.08 cm</div><div class="lbl">Standing still (last pose copied for 1.5 s)</div></div>
</div>

**Sign of overfitting:** on training data it beats standing still (18.09 vs 36.01 cm); on new data it is worse
(29.69 vs 23.08 cm).

The baseline is **worse than standing still**, for two reasons:

1. it memorizes positions (overfitting), and
2. it must predict absolute positions from scratch, with no starting point, so even the next frame (0.1 s ahead) is 26.90 cm off.

Our changes fix both.
