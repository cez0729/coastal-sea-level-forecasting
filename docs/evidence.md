# Reading the results

**Full-day R²** scores all 24 forecast hours together. **Hour 24 R²** scores only the last hour. At that hour, HS-DT uses Multistate alone, so their scores match.

## Which forecasts are compared?

The [original expert comparison](results/main_findings/expert_comparison.csv) asks whether averaging two forecasts can improve on either model alone. The [C4 experiment](results/main_findings/c4_components.csv) asks how much a learned correction adds. It uses a different set of Eta-only runs. Its HS-DT score is 0.731914, compared with 0.735662 in the first experiment.

We also [paired models trained with different random seeds](results/controls/ensemble_scores.csv). At seven stations, averaging two Multistate forecasts gave almost the same R² as averaging Eta-only and Multistate (0.7339 vs. 0.7334). At ten stations, the two Multistate forecasts did better (0.6859 vs. 0.6818). That makes it hard to credit the improvement over a single model to the different training targets alone.

## How useful are the uncertainty estimates?

We kept C4's point forecasts fixed and compared two ways to set the width of its forecast intervals. One uses the same scale for every forecast in a run. The other lets the scale vary. Both use validation data for calibration. The [scores](results/controls/scale_scores_by_seed.csv) show lower CRPS with the varying scale on both networks. A lower CRPS means the predicted distribution scored better against observations. The [95% coverage differences](results/controls/scale_bootstrap.csv) were small and their intervals included zero.

## How did we estimate confidence intervals for the score differences?

The [ensemble and scale analysis](../src/evaluation/ensemble_scale_controls.py) resamples consecutive blocks of hourly forecasts 5,000 times. Each sample uses the same blocks for every model, station, forecast hour and seed. The main block length is 168 hours. We also checked 84 and 336 hours. The intervals describe variation over time for the five saved runs.

The historical analysis uses observations aligned after collection. The Delaware C4 test followed the initial evaluation there. The 84-day backtest overlaps previously examined periods. A new season would let us test forecasts using only data that had arrived by the time each forecast was made.
