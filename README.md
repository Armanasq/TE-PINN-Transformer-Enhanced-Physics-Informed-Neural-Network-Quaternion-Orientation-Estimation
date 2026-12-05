# TE-PINN: Quaternion-Based Orientation Estimation

Companion repository for **TE-PINN: Quaternion-Based Orientation Estimation using Transformer-Enhanced Physics-Informed Neural Networks**, Arman Asgharpoor Golroudbari, arXiv:2409.16214 (2024).

[Preprint](https://arxiv.org/abs/2409.16214) · [DOI](https://doi.org/10.48550/arXiv.2409.16214)

## Method

The preprint investigates quaternion attitude estimation from accelerometer and gyroscope measurements. It combines temporal attention with physics-informed learning based on rotational kinematics and rigid-body dynamics. The paper describes the model, training constraints, experiments and comparison methods.

## Availability

This repository is a preprint companion, not an installable implementation. Training and inference code, model weights, a dependency specification and the experimental outputs are not currently distributed here. Consult the preprint for the reported results; this repository does not independently reproduce them.

In particular, there is no verified runtime benchmark or calibration evaluation in the repository. No API, installation command or hardware support is advertised until the corresponding implementation and evidence are available.

For related released research code, see the [6DoF IMU attitude estimation study](https://github.com/Armanasq/End-to-End-Deep-Learning-Framework-for-Real-Time-Inertial-Attitude-Estimation-using-6DoF-IMU). That repository accompanies a separate publication; it is not a TE-PINN implementation.


No software licence is specified in this repository. The preprint is subject to its own publication terms.

## Author and maintainer

**Arman Asgharpoor Golroudbari**

[ORCID](https://orcid.org/0000-0001-6271-4533) · [Google Scholar](https://scholar.google.com/citations?user=IlAgF9UAAAAJ) · [Academic website](https://armanasq.github.io/) · [GitHub](https://github.com/Armanasq) · [Academic email](mailto:A.Asgharpoor@ut.ac.ir)

## Citation

For the research contribution, cite the arXiv preprint. This citation does not imply journal acceptance. Citation metadata is provided in [CITATION.cff](CITATION.cff).

```bibtex
@misc{asgharpoor2024tepinn,
  author = {Asgharpoor Golroudbari, Arman},
  title = {{TE-PINN: Quaternion-Based Orientation Estimation using Transformer-Enhanced Physics-Informed Neural Networks}},
  year = {2024},
  eprint = {2409.16214},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  doi = {10.48550/arXiv.2409.16214},
  url = {https://arxiv.org/abs/2409.16214}
}
```
