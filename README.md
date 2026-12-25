# UNsim-MFD: Hybrid differentiable traffic simulator with LTM and MFD-based bathtub model

[![PyPi](https://img.shields.io/pypi/v/unsim-mfd.svg)](https://pypi.python.org/pypi/unsim-mfd)

> [!IMPORTANT]
> **An experimental project.** This is a spin-off project from UNsim. There may be bugs and inconsistencies, and the code and API may change.

## Main Features

- Hybrid macroscopic traffic simulator coupling the Link Transmission Model (LTM) with a Macroscopic Fundamental Diagram (MFD)-based generalized bathtub model
- End-to-end differentiable simulation in JAX for MFD calibration and dynamic congestion pricing
- Built on [UNsim](https://github.com/toruseo/UNsim) with shared network syntax and dynamic user optimal (DUO) logit route choice

## Simulation Example

Two-layer Sioux Falls testbed (Sioux Falls freeways above a 5 x 8 urban street grid, 85,000 vehicles):

<img width="600" alt="Two-layer Sioux Falls comparison (LTM vs Bathtub)" src="examples/results/sf2_network_comparison.gif" />

Top: full LTM version.
Bottom: hybrid bathtub version with the central 44 street links aggregated into a single MFD area and 90 outer street links modeled as LTM links.
The lower street layer is shifted left for visual clarity; dark colors indicate congestion.

## Usage

See the example scripts in [`examples/`](examples/) (including the two-layer Sioux Falls scenarios `example03_sf2_ltm.py`--`example05_sf2_calibration.py`).

## Install

```bash
pip install unsim-mfd
```

If you want to use JAX acceleration and automatic differentiation, install a suitable JAX build for your environment (see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).

## Technical Note

This simulator builds on the following models:
- [Link Transmission Model](https://www.mech.kuleuven.be/cib/verkeer/dwn/pub/P2007A.pdf) and [UNsim](https://doi.org/10.48550/arXiv.2604.11380)
- [Dynamic User Optimum](https://doi.org/10.1016/S0191-2615(00)00005-9)
- [Generalized Bathtub Model](https://doi.org/10.1016/j.trb.2020.04.002)

## License

UNsim-MFD is released under the [Apache License 2.0](LICENSE).

## Related Links

- [UNsim](https://github.com/toruseo/UNsim)
- [Toru Seo (Author)](https://toruseo.jp/index_en.html)
- [Seo Laboratory, Institute of Science Tokyo](https://toruseo.jp/lab/en/)
