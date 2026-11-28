## Overview

Where will a person's body be 1.5 seconds from now? **EgoCastPlus** forecasts the full-body 3D pose of the
camera wearer from what a head-mounted camera sees and how the head moves. It builds on
[EgoCast](https://arxiv.org/abs/2412.02903) and is trained and evaluated on the
[Ego-Exo4D](https://ego-exo4d-data.org/) dataset.

The authors of EgoCast did not release trained models, so we re-implemented it from their public code, used our
first full run as the baseline, and then improved both stages of the pipeline.

<div class="cards">
  <div class="card"><div class="num">13.84 cm</div><div class="lbl">Stage 1: current-pose error with a VideoMAE backbone (CFM_V3, from 14.42 cm)</div></div>
  <div class="card"><div class="num">19.78 cm</div><div class="lbl">Forecast, no padding: better than repeating the last pose (23.22 cm)</div></div>
  <div class="card"><div class="num">21.68 cm</div><div class="lbl">Final pipeline with positional padding (harder evaluation): repeating the last pose gives 28.50 cm</div></div>
</div>

All numbers are MPJPE (mean per-joint position error in cm, lower is better) on the Ego-Exo4D validation split,
with the CFM_V3 stage 1. Positional padding also evaluates windows with only part of the history, so its numbers
are higher; compare numbers within one setting only.
