## Stage 2 ablation: what actually helps

Stage 1 = CFM_V2, no padding, validation MPJPE (cm).

| Forecaster | MPJPE (cm) | vs. baseline |
|---|---|---|
| EgoCast baseline | 29.69 | – |
| + A relative input | 21.24 | −28% |
| + B velocity output | 21.39 | −28% |
| + A + B | 20.52 | −31% |
| + C augmentation only | 27.12 | −9% |
| ★ + A + B + C | **19.77** | **−33%** |

<div class="cards">
  <div class="card"><div class="num">−28%</div><div class="lbl">A or B alone: each removes a main cause; both already beat standing still (23.08 cm)</div></div>
  <div class="card"><div class="num">−9%</div><div class="lbl">C alone: without A or B, the model still guesses positions from scratch</div></div>
  <div class="card"><div class="num">19.77 cm</div><div class="lbl">C on top of A + B: less overfitting gives the last step down</div></div>
</div>

### Baseline vs ours: same moment
<figure>
  <img src="assets/compare_basketball.gif" alt="Same 1.5 s window: real ego video, baseline forecast and our forecast">
  <figcaption>One validation window: basketball, the player moves about 1 m in 1.5 s. Mean error over the 15 forecast
  frames: baseline 73.4 cm, ours 19.3 cm. Picked among the windows where our changes help most.</figcaption>
</figure>
