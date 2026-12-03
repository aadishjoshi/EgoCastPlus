## Forecasting model ablation: diffusion inpainting

Diffusion inpainting (as in UniEgoMotion) vs our MLP forecaster: the MLP was the stronger model.

Stage 1 = CFM_V3, with padding, validation MPJPE (cm).

| Forecaster | MPJPE (cm) |
|---|---|
| Repeat last pose | 28.50 |
| Diffusion inpainting | 22.49 |
| ★ MLP forecaster | **21.68** |
