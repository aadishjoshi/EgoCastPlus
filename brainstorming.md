# Brainstorming — forecasting (stage 2) data & model issues

Related: `notes.md` §1 (forecaster input), §3 (stage 1 vs stage 2), §7 (what "past window = 80" means).

---

## 1. Problem we saw

The forecaster (`Dataset_EgoExo_forecast`, `models/network_future.py`) slices each take into fixed windows:
**80 past entries + 15 future entries**, by position in the take's ordered frame list
(`stage1_preds/{split}_pred_best_G.json` → `body` dict).

### a) Short takes are dropped entirely
A take needs ≥ 95 entries for even one window (`len(frames) < window + future → skip`).

| val file | |
|---|---|
| takes | 216 (frames per take: min 4, median 99, max 2556) |
| usable (≥ 95 frames) | 181 |
| **dropped** | **35** |
| forecast windows | 20,588 |

- Example: `uniandes_dance_016_42` has 94 frames → one short → never used.
- Median take (99 frames) yields only ~5 windows.
- The first 79 anchors of *every* kept take are also unusable (~181 × 79 ≈ 14k val windows lost).

### b) Windows span large time gaps
Frame IDs step by 3 (10 fps poses from 30 fps video) but jump where frames are missing. Positions are entry
indices, not time:
- Median: 80 entries ≈ 249 video frames ≈ 8.3 s.
- **Max: 18,178 video frames (~10 min)** in one window — motion from very different moments is stitched
  together and the model treats it as continuous.

### c) Related model issues found while looking at this
- **No positional encoding** in `network_future.py`: `linear_embedding → TransformerEncoder` directly, so
  attention can't distinguish frame 0 from frame 79. Order survives only by accident through flatten + pool.
- **Flatten + `AdaptiveAvgPool1d(256)`** compresses 80×256 into 256 by averaging contiguous 80-value chunks
  (~3 numbers per timestep, mixing unrelated channels). With padding it would also mix pad positions in.
- **Aria loss is unmasked**: `G_lossaria(aria[..., :3], self.aria[..., :3])` averages over all future frames;
  same for MPJVE / aria metrics in `utils/utils_forecast.py`.

---

## 2. What we discussed

**Question:** can learned parameter embeddings replace dropping the data?

**Answer: yes** — pad windows that lack real frames with a learned embedding, and tell the model which
positions are padding. Half of it already works: `skeleton_loss` is masked by `visible`.

```
short take, anchor = index 30:
past:   [PAD ×49 | real ×31]      → learned pad embedding + attention mask
future: [real ×15]   or  [real ×6 | PAD ×9]  → visible = 0 on padded frames
```

The same mechanism (encode *time*, not index) also addresses the gap problem.

### Caveats
- Padding adds **samples, not information**: a window with 10 real frames has less context and will be worse.
- Val set changes (more windows) → old numbers aren't directly comparable.
- Train sampler draws one random anchor per take per epoch → short takes sampled as often as long ones.

---

## 3. Possible routes to resolve

### Step 1 — fix the model's sequence handling (worth doing regardless)
- **Learned positional encoding**: `self.pos = nn.Parameter(torch.zeros(1, window, embed_dim))`, added after
  `linear_embedding`.
- **Replace flatten + `AdaptiveAvgPool1d`** with either:
  - last token `x[:, -1]` (always real, since the anchor is real) — as stage 1 does, or
  - masked mean pooling over real frames, or
  - a learned CLS/query token.

### Step 2 — padding with masks (recovers dropped data)
**Dataset (`Dataset_EgoExo_forecast`)**
- Anchor range `range(window-1, len-future)` → `range(min_past-1, len-1)`, e.g. `min_past = 10`,
  ≥ 1 real future frame.
- Left-pad past with zeros; return `past_mask` (B×80, 1 = real).
- Right-pad future; set `visible = 0` on padded frames; return `future_mask` (B×15).
- Optional: drop take-length filter (or lower it to `min_past + 1`).

**Model (`network_future.py`)**
- `self.pad_token = nn.Parameter(torch.zeros(embed_dim))`; replace embeddings where `past_mask == 0`.
- Pass `src_key_padding_mask = ~past_mask` to `TransformerEncoder`.

**Loss / eval (`ModelEgoCastForecast`, `utils/utils_forecast.py`)**
- Mask the Aria position/rotation losses with `future_mask`.
- Mask MPJVE and aria metrics with `future_mask`.
- Report MPJPE separately for **full** vs **padded** windows; keep a "full windows only" eval mode for
  comparability with current runs.

**Sampling**
- Consider weighting takes by length (or by number of anchors) in the train sampler.

### Step 3 — handle time gaps
Choose one:
- **Time-offset embedding**: encode `(frame_id − anchor_id) / 30` seconds per frame (sinusoidal or bucketed
  learned) instead of / in addition to index position. Model then sees "this frame is 9 min earlier".
- **Cut at gaps**: treat a frame-ID jump above a threshold (e.g. > 3× the nominal step) as a sequence break;
  frames before it become padding. Reuses Step 2's padding code.

### Expected gain
- +35 val takes currently dropped.
- +~14k val windows from early anchors (minus whatever `min_past` excludes).
- Cleaner temporal signal (no stitched 10-minute windows).

### Alternatives (cheaper, less complete)
- **Smaller `window_size`** (e.g. 40 or 20): keeps more takes and anchors with no model change, but less
  context for long takes.
- **Filter only**: drop windows whose span exceeds a gap threshold — fixes (b), worsens (a).

---

## Open questions
- What `min_past` is reasonable? (Measure MPJPE vs number of real past frames.)
- Does a better pooling (Step 1) alone close the gap to the `MPJPE_baseline` (hold-last-pose)?
- Learned pad token vs pure attention masking — with `src_key_padding_mask` the pad value mostly doesn't
  matter for attention; the learned token matters if pooling/last-token touches pad positions or masking is
  dropped.
- Should the time-offset embedding replace index-based positional encoding entirely?
