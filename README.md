### Diffusion-Based Synthetic Data Augmentation for Peak-Flow Forecasting

This repository provides the implementation of a physics-guided conditional diffusion framework for synthetic flood event generation and data augmentation in Transformer-based streamflow forecasting.

The framework aims to improve forecasting performance under high-flow conditions by addressing the limited representation of hydrological extremes in observed training datasets.

### Methodological Framework
The framework integrates:
- Conditional diffusion-based generation of paired precipitation and discharge sequences.
- Empirical catchment water-balance constraints during reverse diffusion sampling.
- Hydrological screening and synthetic event selection.
- Synthetic data augmentation for Transformer-based streamflow forecasting.
- Evaluation of overall and high-flow forecasting performance across multiple lead times and augmentation configurations.

### Data Availability
The hydrometeorological datasets used in this study were obtained from publicly accessible sources:
- Streamflow: U.S. Geological Survey (USGS).
- Precipitation: NCEP Stage IV multisensor precipitation dataset.
- Evapotranspiration: North American Land Data Assimilation System (NLDAS).

### Acknowledgments
This material is based upon work supported by the National Science Foundation under Grant Number 2226936 and the U.S. Department of Education under Grant Number ED#P116S210005. Any opinions, findings, and conclusions, or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the National Science Foundation and the U.S. Department of Education.

