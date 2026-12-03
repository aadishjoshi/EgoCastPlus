## Best results: CFM_V3 + full pipeline

Stage 1 = CFM_V3, MLP forecaster + A + B + C + GT cleanup, validation MPJPE (cm), stride 1.

<div class="cards">
  <div class="card"><div class="num">19.78 cm</div><div class="lbl">No padding: full-history windows. Repeating the last pose: 23.22 cm</div></div>
  <div class="card"><div class="num">21.68 cm</div><div class="lbl">With padding (final): also partial-history windows. Repeating the last pose: 28.50 cm</div></div>
</div>

Padding adds windows with partial history, so it is a harder evaluation set; compare numbers within one setting only.
