# PhysTwin-BMS: Physics-Informed Digital Twin for Battery SoC/SoH Co-Estimation & Long-Term Prognostics

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Framework: PyBaMM + PyTorch](https://img.shields.io/badge/Framework-PyBaMM%20%7C%20PyTorch-orange.svg)](https://pybamm.org/)

---

## ⚡ Overview

**PhysTwin-BMS** is a next-generation Battery Digital Twin framework designed to overcome the core limitations of existing literature:
1. **Unmeasurable Internal Dynamics:** Reconstructs internal state variables (core temperature, anode overpotential, lithium plating margin) from external non-invasive telemetry ($V, I, T_{surface}$).
2. **Coupled SoC & SoH:** Connects fast second-by-second electrochemical dynamics with multi-cycle degradation physics (SEI layer growth, active material loss, resistance increase).
3. **Physics-Informed Hybrid Architecture:** Enforces conservation of charge and overpotential constraints directly into surrogate neural training to prevent unphysical hallucinations.
4. **Long-Term Knee-Point Forecasting:** Predicts the non-linear inflection point where battery capacity drops abruptly.

---

## 📁 Repository Structure

```text
Soc-digitwin/
├── configs/
│   └── config.yaml               # Cell chemistry, drive cycle & training hyperparams
├── data/
│   ├── raw/                      # Raw benchmark datasets (e.g. Stanford/MIT, SNL)
│   └── processed/                # Normalized tensors & simulation dumps
├── notebooks/
│   └── 01_kaggle_pipeline.ipynb  # Self-contained Kaggle/Colab GPU training pipeline
├── scripts/
│   ├── generate_synthetic_data.py # Stimulate PyBaMM digital twin under drive cycles
│   ├── train_surrogate.py        # Train the Physics-Informed surrogate model
│   └── evaluate_longterm.py      # Evaluate SoC/SoH tracking & knee-point accuracy
├── src/
│   ├── twin/                     # High-fidelity electrochemical simulation (PyBaMM)
│   │   ├── cell_models.py        # NMC / LFP parameter definitions
│   │   ├── experiments.py        # Drive cycles (WLTP, US06, dynamic CCCV)
│   │   └── simulator.py          # PyBaMM solver & state extractor
│   ├── models/                   # Physics-Informed Neural Networks & Prognostics
│   │   ├── pinn.py               # PINN-GRU / State-Space surrogate
│   │   ├── loss.py               # Physics losses: Coulomb counting, Ohmic law
│   │   └── health_model.py       # Multi-cycle capacity fade & RUL predictor
│   ├── online/                   # Runtime Digital Twin & Synchronization
│   │   ├── observer.py           # Real-time state observer / parameter updater
│   │   └── what_if.py            # Fast forward simulation (plating risk alert)
│   └── utils/
│       ├── metrics.py            # RMSE, MAE, Max Error, Knee-point error
│       └── plotting.py           # Publication-grade visualization routines
├── tests/
│   └── test_twin.py              # Sanity checks and unit tests
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Execution Strategy: Local vs. Cloud (Kaggle / Colab)

To handle computational demands smoothly:
* **Local Machine (PC):**
  * Architecture design and testing.
  * Fast single-cycle simulations for debugging and verification.
  * Real-time plotting, telemetry playback, and evaluation metrics.
* **Cloud (Kaggle GPU / Colab):**
  * Heavy multi-cycle degradation data generation (hundreds of cycles across varying temperatures).
  * Neural network surrogate training with batch optimization.
  * Use `notebooks/01_kaggle_pipeline.ipynb` which is self-contained and pre-configured for free cloud execution.

---

## 🛠️ Getting Started

### 1. Installation
```bash
pip install -r requirements.txt
```

### 2. Run a Quick Physics Twin Simulation
```bash
python scripts/generate_synthetic_data.py --cycles 1 --drive-cycle WLTP
```

### 3. Train the Physics-Informed Surrogate
```bash
python scripts/train_surrogate.py --epochs 50 --config configs/config.yaml
```

---

## 📄 License
MIT License.
