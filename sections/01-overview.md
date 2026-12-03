## Overview

Where will a person's body be 1.5 seconds from now? **EgoCastPlus** forecasts the full-body 3D pose of the
camera wearer from what a head-mounted camera sees and how the head moves. It builds on
[EgoCast](https://arxiv.org/abs/2412.02903) and is trained and evaluated on the
[Ego-Exo4D](https://ego-exo4d-data.org/) dataset.

The authors of EgoCast did not release trained models, so we re-implemented it from their public code, used our
first full run as the baseline, and then improved both stages of the pipeline.

<div class="cards">
  <div class="card"><div class="num">13.84 cm</div><div class="lbl">Stage 1: current-pose error with a VideoMAEV2 backbone (CFM_V3, from 14.42 cm)</div></div>
  <div class="card"><div class="num">19.78 cm</div><div class="lbl">Forecast, no padding: 33% better than our re-implemented EgoCast baseline (29.69 cm)</div></div>
  <div class="card"><div class="num">21.68 cm</div><div class="lbl">Final pipeline with positional padding (harder evaluation): repeating the last pose gives 28.50 cm</div></div>
</div>

All numbers are MPJPE (mean per-joint position error in cm, lower is better) on the Ego-Exo4D validation split,
with the CFM_V3 stage 1. The baseline (29.69 cm) used CFM_V2; with that same stage 1 our forecaster gives 19.77 cm,
also 33% better. Positional padding is a harder evaluation setting, so its numbers are higher.
