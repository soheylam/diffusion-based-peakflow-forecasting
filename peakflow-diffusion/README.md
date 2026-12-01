# Diffusion-Based Synthetic Data Augmentation for Peak-Flow Forecasting

Research implementation of a hydrologically constrained conditional diffusion model for generating paired hourly precipitation and streamflow flood events. The model uses a 1D U-Net DDPM denoiser, classifier-free guidance, deterministic DDIM sampling and event-scale water-balance guidance.

## Setup

Python 3.10 or newer is recommended. Install a PyTorch build appropriate for your CPU or CUDA environment, then install the dependencies:

## Temporal partitioning

The first 70% of the hourly CSV defines the forecasting training period. Only complete events ending before the first forecasting validation observation are eligible for diffusion training or validation. The latest approximately 10% of eligible events form the diffusion validation subset (rounded down). Later complete events are held out; boundary-crossing events are excluded. Scalers, physical bounds and main sampling conditions use original diffusion-training events only.

## Outputs

All outputs are written to `--output_dir`.

| Output | Purpose |
|---|---|
| `synthetic_events_<tag>.npz` | Main generated event pool, prior to downstream screening |
| `synthetic_events_<tag>_step*.npz` | Intermediate diagnostic samples |
| `synthetic_events_<tag>_bestval.npz` | Samples from minimum-validation-loss checkpoint, if available |
| `synthetic_events_<tag>_testcond.npz` | Held-out-conditioned diagnostic only; **never use for forecasting training** |
| `synthetic_events_<tag>_unconstrained.npz` | Samples without water-balance guidance/projection |
| `ema_<tag>.pt` | Final EMA weights |
| `training_history_<tag>.csv` | Logged training/validation loss |
| `run_config_<tag>.json` | Run arguments and partition counts |

