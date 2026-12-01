# `semicon-hybrid-twin`

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24701487.svg)](https://doi.org/10.5281/zenodo.24701487)


## Citation
Allen Sr, C. (2026). *Physics-Anchored Hybrid Digital Twins with Innovation-Triggered Drift Resets and Proportional Out-of-Distribution Conformal Calibration for Semiconductor Process Control*. Zenodo. https://doi.org/10.5281/zenodo.24701487


**Physics-Anchored Hybrid Digital Twins with Innovation-Triggered Drift Resets and Proportional Out-of-Distribution Conformal Calibration for Semiconductor Process Control**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-1--Command%20Tables%20I--V-orange.svg)](#one-command-paper-reproduction)

---

## Overview

`semicon-hybrid-twin` is a calibrated virtual metrology and run-to-run (R2R) process optimization framework designed for sparse semiconductor fabrication data. Pure machine learning surrogates fail unpredictably when extrapolating beyond trained recipe grids, while static mechanistic models accumulate systematic error during chamber seasoning and discrete post-maintenance resets.

This framework decomposes wafer metrology responses into three interpretable components wrapped in finite-sample **split conformal prediction intervals**:

$$\hat{\mathbf{y}}_{i,k} = \mathbf{f}_{\text{phys}}(u_k; \hat{\theta}) + \mathbf{g}_{\text{drift}}(u_k; \hat{\psi}_i) + \hat{\mathbf{r}}_{\phi}(u_k)$$

1. **Mechanistic Process Physics ($\mathbf{f}_{\text{phys}}$):** Anchors extrapolation in domain physics—supporting **Deal–Grove** thermal oxidation (dry $\text{O}_2$ and wet $\text{H}_2\text{O}$), coupled **Langmuir-ion** plasma etching (`Depth` + `WIWNU %`), and **Preston’s Law** Chemical Mechanical Planarization (`MRR`).
2. **Latent Lot/Run Drift Separation ($\mathbf{g}_{\text{drift}}$):** Isolates low-dimensional equipment offsets ($\psi_i$) during joint training so chamber aging does not corrupt global physical constants.
3. **Innovation-Triggered Gauss–Newton Reset:** Tracks gradual drift via projected gradient steps while snapping $\psi_t$ in **1 wafer run** via a damped Gauss–Newton solve whenever the normalized innovation exceeds $|z_t| > 2.5$ (eliminating post-maintenance recovery lag).
4. **Magnitude-Proportional OOD Split Conformal Calibration:** Scales nonconformity denominators by predictive GP uncertainty and proportional Mahalanobis out-of-distribution (OOD) distance, maintaining full empirical coverage under temperature and power extrapolation without inflating in-distribution intervals.

---

## Installation

```bash
git clone [https://github.com/Cha-Chi-816/semicon-hybrid-twin.git](https://github.com/Cha-Chi-816/semicon-hybrid-twin.git)
cd semicon-hybrid-twin
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install numpy pandas scipy scikit-learn
