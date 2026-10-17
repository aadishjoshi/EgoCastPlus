# EgoCast pose visualization

`visualize_results.py` renders the 3D body-pose outputs written by `main_test_egocast.py`
(`results/EgoCast_Video/EgoCast/videos/{split}_pred.json`, `_gt.json`, `_baseline.json`)
into per-frame images, per-take GIFs and summary charts.

## Requirements

- Python packages already in the env: `numpy`, `matplotlib`, `Pillow`, `tqdm`
  (no OpenCV / ffmpeg needed; animations are written as GIFs)
- Ego frames extracted by `video2frame.py` at
  `/home/jmk445/datasets/egodataset/dataset/image_takes/aria_214/<take_uid>/<frame>.png`
  (optional - panels show "ego frame not found" if missing)

## Quick start

Run from the repo root:

```bash
python visualize_results.py                                   # 4 takes, one per activity
python visualize_results.py --select worst --num_takes 5      # 5 highest-error takes
python visualize_results.py --select best  --num_takes 5      # 5 lowest-error takes
python visualize_results.py --takes uniandes_dance_016_42 --stride 2
python visualize_results.py --num_takes 0 --workers 32        # every take (~40k frames, slow)
python visualize_results.py --summary_only                    # charts + metrics only
```

To visualize a different checkpoint (e.g. `results/EgoCast_Video/EgoCast/models/500_G.pth`),
first re-run `main_test_egocast.py` with `pretrained_netG` pointing at it so the JSONs are
regenerated - the visualizer only reads the JSONs, it does not load checkpoints.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--results_dir` | `results/EgoCast_Video/EgoCast/videos` | folder with `{split}_pred/gt/baseline.json` |
| `--split` | `val` | split prefix of the JSON files |
| `--image_root` | `.../image_takes/aria_214` | ego frames root; `""` to skip |
| `--out_dir` | `results/EgoCast_Video/EgoCast/visualizations` | output folder |
| `--takes` | – | take uids or substrings of take names (overrides `--select`) |
| `--num_takes` | `4` | how many takes to render (`<=0` = all) |
| `--select` | `diverse` | `diverse` (one per activity), `first`, `best`, `worst`, `random` |
| `--seed` | `0` | seed for `--select random` |
| `--stride` | `1` | render every Nth annotated frame |
| `--max_frames` | `0` | cap frames per take (`0` = no cap) |
| `--trail` | `15` | head-trail length in frames |
| `--orbit` | `90` | degrees the 3D camera orbits over a take (`0` = fixed camera) |
| `--dpi` | `100` | image resolution (figure is 16x7 in) |
| `--fps` | `10` | GIF frame rate (annotations are ~10 Hz) |
| `--no_gif` | off | save PNGs only |
| `--no_baseline` | off | ignore `{split}_baseline.json` |
| `--summary_only` | off | skip per-frame rendering |
| `--workers` | `8` | parallel processes (one take per process) |

## Output layout

```
results/EgoCast_Video/EgoCast/visualizations/
├── summary/
│   ├── metrics.json            # overall, per-joint and per-take MPJPE
│   ├── per_joint_mpjpe.png     # 17 joints: EgoCast, EgoCast root-aligned, baseline root-aligned
│   ├── per_take_mpjpe.png      # takes sorted by error, EgoCast vs baseline
│   └── per_activity_mpjpe.png  # dance / basketball / covid / bike / ...
└── <take_name>/
    ├── 00000_frame1406.png     # one image per rendered frame
    ├── ...
    └── <take_name>.gif
```

## What each frame shows

1. **Ego view** - the Aria RGB frame for that timestamp.
2. **3D body pose** - ground truth (gray) vs EgoCast prediction (blue); left limbs drawn lighter.
   - dashed tethers from each GT joint to its predicted joint (the error)
   - faint orange baseline skeleton (root-aligned, see notes)
   - floor grid with skeleton shadows and a fading head trail
   - camera slowly orbits across the take
3. **Bird's-eye root trajectory** - hip-center path from above, GT vs prediction.
4. **MPJPE timeline** - per-frame error for EgoCast and baseline, with a cursor at the current frame.

## Data conventions / notes

- Joints follow the COCO-17 order used in `data/dataset_egoexo.py`
  (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles).
- In the JSONs **−X is up**; the script maps `(x, y, z) → (z, y, −x)` for display.
- Joints without GT annotation are `NaN` and are excluded from error metrics
  (e.g. seated takes often lack GT legs, so only the predicted legs appear).
- `val_baseline.json` is in a different coordinate frame (~3.2 m offset from GT), so it is
  translated onto the GT hip center per frame before drawing/scoring. If it is meant to share
  the prediction's frame, check how it was exported.
- Per-take activity is inferred from keywords in the take name; unmatched takes are `other`.
- Speed: ~0.5 s per frame per worker (a ~100-frame take takes 15–20 s).

## Current results (val, `1000_G.pth`, 216 takes, 40,222 frames)

| Metric | Value |
|---|---|
| EgoCast MPJPE | 16.1 cm |
| EgoCast MPJPE (root-aligned) | 16.1 cm |
| Baseline MPJPE (root-aligned) | 53.8 cm |

- Best activities: covid (8.3 cm), CPR (8.7 cm), piano (9.7 cm) - mostly seated/static.
- Worst activities: dance (20.7 cm, n=81), soccer (38.7 cm, n=7).
- Per joint: head ~6 cm (best), ankles ~33 cm (worst) - consistent with head-mounted input.
- Failure mode: on dance takes the prediction stays nearly in place while the GT travels
  (visible in the bird's-eye panel, e.g. `uniandes_dance_016_42`, ~45 cm mean).
