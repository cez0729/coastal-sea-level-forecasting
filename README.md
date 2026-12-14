# Coastal Sea-Level Forecasting

This project studies 24-hour forecasting of non-tidal sea-level residuals at coastal stations. The main research path uses two Graph WaveNet experts, a fixed HS-DT combination, and the C4 residual correction model.

The code is arranged for readers who want to understand the model idea first, inspect the results second, and run the lightweight checks before attempting a full experiment.

## What the project does

- Uses the previous 24 hours of observations and environmental inputs.
- Trains an Eta-only expert for the sea-level residual.
- Trains a Multistate expert with auxiliary current and wave-related targets.
- Combines the experts with the fixed HS-DT rule.
- Applies C4 as a bounded residual correction with a predictive scale.

![HS-DT and C4 architecture](docs/figures/hsdt_c4_architecture.png)

## Main results

The seven-station historical benchmark gives the following five-seed averages.

| Model | Sequence R² | MSE | Lead-24 R² |
| --- | ---: | ---: | ---: |
| Eta-only | 0.7206 | 0.009439 | 0.5828 |
| Multistate | 0.7250 | 0.009289 | 0.6153 |
| HS-DT | 0.7319 | 0.009056 | 0.6153 |
| C4 | 0.7391 | 0.008815 | 0.6190 |

C4 improves the historical sequence score over HS-DT and reduces mean squared error by about 2.66%. A ten-station Delaware evaluation is kept as supporting evidence. The result tables are in [`results/main_findings`](results/main_findings).

![Main findings](docs/figures/hsdt_c4_findings.png)

## Code map

```text
src/       models, data preparation, training, and evaluation
scripts/   checks, result viewer, and data preparation entry points
tests/     synthetic model contract tests
results/   compact tables and figures used in the README
docs/      data notes, evidence notes, and the manuscript PDF
```

Important entry points include `src/models/graph/graph_wavenet.py`, `src/models/ensemble/hsdt.py`, `src/models/correction/c4.py`, and `src/evaluation/ensemble_scale_controls.py`.

## Quick start

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/show_results.py
```

Full training requires the processed forcing files described in [`docs/data.md`](docs/data.md). Those source products are not bundled. The small station and bathymetry metadata files are in `docs/`.

## Research roadmap

The public release is a working research base. The next steps are planned around a small number of questions.

1. Add a clean forward-time evaluation whose dates are fixed before scoring.
2. Port the main HS-DT and C4 path to MATLAB for a second implementation.
3. Test the same model definitions on an additional coastal region.
4. Study when wind stress, pressure anomalies, tide phase, and wave conditions are associated with larger C4 corrections.
5. Improve uncertainty evaluation with calibration, CRPS, and event-level coverage.
6. Prepare a smaller public data recipe so another researcher can rebuild the feature table from the original providers.

These plans extend the current model path. They do not change the definitions of HS-DT or C4 in the existing result tables.

## Data and paper

The target is observed water level minus astronomical tide. Sources include NOAA CO-OPS, NDBC, ERA5, Copernicus Marine, and GEBCO. See [`docs/data_sources_original.md`](docs/data_sources_original.md) for source notes and [`docs/manuscript.pdf`](docs/manuscript.pdf) for the current paper draft.

## Current status

The repository contains the main model code, compact result tables, synthetic checks, and a readable manuscript. Full forcing files and trained checkpoints remain outside the public tree because of size and source-access constraints.
