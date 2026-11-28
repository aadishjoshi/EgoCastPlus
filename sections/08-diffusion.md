## Diffusion-inpainting forecaster

<div class="warn">⚠ Draft: content needs revision</div>

Following UniEgoMotion, we also tried a generative forecaster: a diffusion model that starts from noise and refines
the future poses over several denoising steps, filling in ("inpainting") the future frames given the observed past.
It uses the same relative input and augmentation as our MLP forecaster (no velocity output).

The comparison with the MLP forecaster is in the Results below.
