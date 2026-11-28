# EgoCastPlus project page

Live at **https://aadishjoshi.github.io/EgoCastPlus/** (GitHub Pages, branch `gh-pages`).

## How to edit

Each block on the page is one Markdown file in `sections/`. Edit only the file you need:

| File | Block |
|---|---|
| `sections/01-overview.md` | Overview + headline numbers |
| `sections/02-background.md` | Task, Ego-Exo4D, keypoints, MPJPE, related papers |
| `sections/03-egocast.md` | EgoCast pipeline + research gaps |
| `sections/04-baseline.md` | Re-implemented baseline, overfitting |
| `sections/05-extensions.md` | Changes A / B / C |
| `sections/06-stage1.md` | Stage 1 progress (CFM versions) |
| `sections/07-ablation.md` | Stage 2 ablation + comparison GIF |
| `sections/08-diffusion.md` | Diffusion-inpainting forecaster |
| `sections/09-results.md` | Best results (padding / no padding) + model ablation |
| `sections/10-findings.md` | Key findings |
| `sections/11-links.md` | Slides, code, references |

To add a block (e.g. "Research direction"): create `sections/12-direction.md` starting with
`## Research direction`, then add `{ "id": "direction", "nav": "Direction", "file": "12-direction.md" }` to
`sections.json` where it should appear. Leave out `"nav"` to keep it out of the top menu.

Then:

```
git add sections/<file>.md
git commit -m "Update <block>"
git push
```

The page updates about a minute after the push.

- **Images / GIFs:** put the file in `assets/` and write `<img src="assets/name.png" alt="...">` (or `![alt](assets/name.png)`).
- **Highlight a table row:** start its first cell with `★`.
- **Draft warnings:** blocks marked with `<div class="warn">⚠ Draft: content needs revision ...</div>` are drafts.
  Fix the text, then delete that line. Check before submitting: `grep -rn 'class="warn"' sections/` should print nothing.
- **Add, remove or reorder blocks:** edit `sections.json` (`file` = the Markdown file, `nav` = the label in the top menu).
- **Slides:** replace `assets/Group5_EgoCastPlus.pdf` and `assets/Group5_EgoCastPlus.pptx` with the final versions.
- `index.html` is only the frame; you do not need to touch it.

## Preview locally

The page loads its blocks with `fetch`, so open it through a small web server, not by double-clicking:

```
python -m http.server 8000
```

then open http://localhost:8000.
