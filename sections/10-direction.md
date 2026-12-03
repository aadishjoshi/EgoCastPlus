## Research direction: persistent scene memory

EgoCast and UniEgoMotion treat each frame window independently. But a person navigating an environment is building a
spatial map as they move. A 3D Gaussian Splatting (3DGS) map accumulates over time: every new gait-phase match adds
more Gaussians to regions already visited.

1. **Phase match** → approximate relative pose (fast, cheap, always available)
2. **Feature matching** → precise relative pose (refines the approximation)
3. **3DGS update** → correct Gaussian placement (needs the precise pose)

<figure>
  <img src="assets/gait_phase.jpg" alt="Frames selected at the same gait phase, the vertical head acceleration signal, its FFT and instantaneous phase">
  <figcaption>Gait-phase matching on a basketball take (sfu_basketball_03_30): frames picked at the same phase of the
  vertical head acceleration (f0 = 1.13 Hz).</figcaption>
</figure>

Related work:
- *EgoHMP: Achieving Precise Human Motion Prediction in 3D Scenes via Egocentric Cues*
- *EgoGaussian: Dynamic Scene Understanding from Egocentric Video with 3D Gaussian Splatting*
- *EgoNav: Egocentric Scene-aware Human Trajectory Prediction* ([arXiv:2403.19026](https://arxiv.org/abs/2403.19026))
