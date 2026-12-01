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

`semicon-hybrid-twin` is a hybrid digital twin and run-to-run (R2R) process optimization framework evaluated on simulated and benchmark semiconductor unit-process scenarios. Purely data-driven surrogates can lose reliability when extrapolating beyond sparse Design-of-Experiments (DOE) grids, while static mechanistic models can accumulate error across chamber seasoning and discrete maintenance shifts.

This framework decomposes wafer metrology responses into interpretable components wrapped in finite-sample **split conformal prediction intervals**:

$$\hat{\mathbf{y}}_{i,k} = \mathbf{f}_{\text{phys}}(u_k; \hat{\theta}) + \mathbf{g}_{\text{drift}}(u_k; \hat{\psi}_i) + \hat{\mathbf{r}}_{\phi}(u_k)$$

1. **Mechanistic Process Physics ($\mathbf{f}_{\text{phys}}$):** Anchors baseline behavior in process models—including **Deal–Grove** thermal oxidation (dry $\text{O}_2$ and wet $\text{H}_2\text{O}$), coupled **Langmuir-ion** plasma etching (`Depth` + `WIWNU %`), and **Preston’s Law** Chemical Mechanical Planarization (`MRR`).
2. **Latent Lot/Run Drift Separation ($\mathbf{g}_{\text{drift}}$):** Estimates low-dimensional equipment/run drift states ($\psi_i$) alongside global parameters ($\theta$) to separate chamber shifts from baseline process trends.
3. **Innovation-Triggered Gauss–Newton Reset:** Combines gradual drift updates with a damped Gauss–Newton step when standardized innovations exceed a reset threshold ($|z_t| > \tau_{\text{reset}}$) to address abrupt maintenance jumps.
4. **Magnitude-Proportional OOD Split Conformal Calibration:** Scales conformal nonconformity denominators using predictive GP variance and proportional Mahalanobis out-of-distribution (OOD) distance to support empirical coverage under parameter extrapolation.

---

## Installation

```bash
git clone [https://github.com/Cha-Chi-816/semicon-hybrid-twin.git](https://github.com/Cha-Chi-816/semicon-hybrid-twin.git)
cd semicon-hybrid-twin
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install numpy pandas scipy scikit-learn
