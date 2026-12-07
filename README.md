# Finite domains filter instability modes in pressurized lattices

Computation code and numerical data for Joohan Nam's Letter, arXiv:2610.38501, version 2. This release also retains the computations and data for *Ordered patches cap the stability of disordered frameworks* in `v1/`.

## Install

Use Python 3.12 and install the numerical dependencies:

```text
python -m pip install -r requirements.txt
```

## Reproduce the results

Run these commands from the repository root. They recalculate statistics from the saved numerical records; they do not repeat the large eigenvalue searches or continuations. Failed forecasts count as misses, and finite-error statistics use the converged forecasts.

| Result family | Command | Results |
|---|---|---|
| Random composites | `python -B reproduce.py random` | Original 70-case scores and condition subsets, including 56/70 and 26/30 |
| Ablations | `python -B reproduce.py l1a` | Original transfer, isolated inclusion, scalar clamp and tensor clamp comparisons |
| Short-wave reductions | `python -B reproduce.py l1b` | Size fits and short-wave, curvature and global-correction scores |
| Refined crystal searches | `python -B reproduce.py l1c` | Revised scores, error distribution, shielding, clamping, pressure shifts, mode census and mesh checks |
| Spectral-width bridge | `python -B reproduce.py l1d` | 64-case correlation, class separation and failed joint pass criterion |
| Wave packets | `python -B reproduce.py wavepacket` | Admissible-field bounds, branch values, regime estimates and operator checks |
| Nonlinear scope | `python -B reproduce.py nonlinear` | All 14 classifications: 11 resolved, including 3/5 invariant and 8/9 symmetry-breaking cases |

Add `--output results.json` to save a result. Add `--smoke --work work/check` to execute a small numerical kernel check as well. Use a separate work directory for each family.

## Recompute numerical solutions

`compute.py` runs a selected net in a new private directory using the production numerical kernels. It copies inputs there and replaces only the selected outputs. For example:

```text
python -B compute.py forecast --net pcs --work work/forecast
python -B compute.py reference --net pcs --work work/reference
python -B compute.py l1a --net pcs --work work/ablation
python -B compute.py l1b --net pcs --work work/shortwave
python -B compute.py l1c --net pcs --work work/crystals
python -B compute.py l1d --net pcs --work work/width
python -B compute.py wavepacket --net ncj --radius 6 --work work/packet
python -B compute.py nonlinear --net vnf --work work/continuation
```

The reference and continuation calculations can be large. Calculations run sequentially with one numerical thread. The crystal command includes the acoustic-direction completion. Nonlinear runs generate their own displacement checkpoints; the release contains numerical continuation records, not the large checkpoint arrays. The 14-case sample includes unresolved cases, not 14 completed continuations. The supplied geometry records suffice for these Paper B commands. See `v1/README.md` for the earlier computations and their optional external datasets.

## Layout

- `paper_b/`: analysis modules and portable solver sources.
- `data/random/`, `data/analysis/`, `data/nonlinear/`: forecasts, references, ablations and continuations.
- `data/inputs/`: graph records and numerical input definitions.
- `data/prl_v33/`: numerical records from the v33 results bundle, retaining its v31/v32 lineage.
- `v1/`: earlier scientific release and documentation.
- `SHA256SUMS.json`: file integrity manifest.

Numerical data and algorithms are retained. Local execution metadata and source-location records are omitted; solver paths and continuation adapters are portable. Cost comparisons are supplied as dimensionless ratios and degrees of freedom; raw execution timings are omitted. No plotting or manuscript-building tools are included.

## Citation and license

Joohan Nam, *Finite domains filter instability modes in pressurized lattices: code and data*, version 2.0.0. Concept DOI: <https://doi.org/10.5281/zenodo.23682286>. Cite the article and the deposited version when available. Machine-readable citation: `CITATION.cff`.

MIT license, unchanged from version 1.0.0. See `LICENSE`.
