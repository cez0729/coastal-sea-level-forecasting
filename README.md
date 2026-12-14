# Coastal Sea-Level Forecasting

How far will the water rise above or fall below the predicted tide over the next 24 hours? We use the past day of observations at seven stations in the northeastern US to forecast that difference, known as the **non-tidal residual**, hour by hour.

[Paper](docs/manuscript.pdf) · [Results](docs/results/main_findings) · [Data sources](docs/data.md) · [Training guide](docs/reproduction.md)

## Why use two models?

Nearby stations often experience the same weather. We use [Graph WaveNet](src/models/graph/graph_wavenet.py) to share information between stations and train two versions on the same inputs. **Eta-only** predicts the residual. **Multistate** also predicts currents and a measure of wave effects.

[HS-DT](src/models/ensemble/hsdt.py) averages the two forecasts for hours 1–23 and uses Multistate alone for hour 24. But what if both models miss in the same direction?

[C4](src/models/correction/c4.py) keeps both models fixed. It can adjust their weights, add a small correction to the forecast and estimate how uncertain each prediction is.

![How the two Graph WaveNet forecasts feed into HS-DT and C4](docs/figures/hsdt_c4_architecture.png)

## What we found

On the seven-station historical test, HS-DT scored **0.7357** across all 24 hours, ahead of Eta-only (0.7261) and Multistate (0.7250). These are average R² scores over five runs. In a [separate comparison](docs/evidence.md) at these stations, averaging two Multistate forecasts worked about as well as averaging one forecast from each model.

The C4 experiment used a different set of Eta-only runs, so we recalculated HS-DT with the same experts that C4 used. Here’s what changed when we added each part of C4.

| Forecast | R² across 24 hours | R² at hour 24 | Mean squared error across 24 hours (m²) |
| --- | ---: | ---: | ---: |
| HS-DT | 0.7319 | 0.6153 | 0.009056 |
| Adjust weights only | 0.7304 | 0.6160 | 0.009109 |
| Add a correction only | 0.7384 | 0.6174 | 0.008838 |
| Full C4 | 0.7391 | 0.6190 | 0.008815 |

C4 reduced mean squared error by **2.66%** compared with HS-DT. The correction alone accounted for most of that gain. Adjusting the weights alone slightly hurt accuracy across the full day.

In a follow-up test at ten stations along Delaware Bay and the Delaware River, C4 raised the full-day R² from 0.6803 to 0.6880. At hour 24, the scores were almost identical (0.5743 and 0.5741).

![Expert forecasts, C4 components, gains across the two networks and uncertainty scores](docs/figures/hsdt_c4_findings.png)

## What we want to try next

- **Test on a new season.** Set the dates and freeze the models before looking at the results. Use only observations available when each forecast is issued.
- **Find out when corrections help.** During strong winds or sudden pressure drops, check whether C4 reduces errors or simply makes larger adjustments.
- **Look beyond the East Coast.** Repeat the comparison on a coastline with a different tidal range and track how often unusually high water levels fall outside our forecast intervals.

## Try it locally

Run these commands from the repository root with Python 3.11. The tests use sample inputs and the last command prints the saved results. Training requires the [full data files](docs/data.md) and starts with [these steps](docs/reproduction.md).

```bash
python -m pip install -r src/requirements.txt
python -m unittest discover -s src/tests -v
python src/scripts/show_results.py
```
