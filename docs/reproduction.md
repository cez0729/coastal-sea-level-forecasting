# Running the experiments

Run commands from the repository root. The [README](../README.md) shows how to install dependencies and view saved scores. To redraw the two figures, run `python src/scripts/build_readme_figures.py`.

## Train the models

Prepare the [station inputs](data.md). The repository includes station locations, depths and [training settings](../src/PROTOCOL.json). The time series and trained weights are separate. Start with one seed and train the two experts first.

```bash
python src/scripts/check_data.py
python src/scripts/train_experts.py --seeds 42 --epochs 120
```

This also computes HS-DT. Once both checkpoints are ready, train C4 with the same seed.

```bash
python src/models/correction/c4.py --seeds 42 --variants C4_HSDT_FROZEN_NO_PHYS --eta-results-root results/tier_a_graph_wavenet --multi-results-root results/tier_a_graph_wavenet
```

For five runs, replace `--seeds 42` in both commands with `--seeds 42 123 2024 2025 3407`. New runs go to `results/`. The [saved tables](results/) stay in `docs/results/`.

The experts are selected by validation error on the sea-level residual. For frozen C4, the training loss combines Gaussian negative log-likelihood with half the [Multistate loss](../src/training/weighted_losses.py). The latter uses C4's corrected residual and the frozen auxiliary predictions. Validation Gaussian negative log-likelihood selects the C4 checkpoint.

## Compare ensembles and forecast intervals

To rerun the [controls](evidence.md), provide the saved predictions for each network. For seed 42 the files go here.

```text
data/prediction_caches/
  historical_7/seed_42/{validation_predictions,test_predictions}.npz
  external_10/seed_42/{validation_predictions,test_predictions}.npz
```

Repeat for seeds 123, 2024, 2025 and 3407. Each file needs `true_residual`, `pred_residual`, `eta_pred`, `multi_pred_states`, `sigma_residual` and `station_ids`. Keep the hourly forecasts in time order. Run `python src/evaluation/ensemble_scale_controls.py` to write the comparison tables to `output/controls/`.
