# Peak-flow forecasting with diffusion-based synthetic augmentation

Research implementation accompanying *Diffusion-Based Synthetic Data Augmentation for Peak-Flow Forecasting*. The default experiment is deterministic; the original optional Gaussian forecasting branch is retained.

## Installation

Use Python 3.10+ in a virtual environment and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

For GPU execution, install a PyTorch build appropriate for your CUDA environment. Run commands from the repository root. No private paths or research datasets are distributed here.

## Provenance and outputs

The audit requires `train_idx` referring to the original observed event archive and checks exclusive event ends against the first validation hour. If `val_idx` is available it is audited as well; otherwise a warning is printed. 

Outputs include `run_config.json` (settings, versions, input hashes), `normalization.json`, `event_selection_order.csv`, model checkpoints, `validation_ranking.csv`, `test_baseline_and_selected.csv`, `forecast_metrics_by_seed.csv`, `forecast_metrics_all_leads.csv`, `forecast_metrics_pooled_12h.csv`, `peak_window_metrics.csv`, `augmentation_improvement_12h.csv`, and training history.

