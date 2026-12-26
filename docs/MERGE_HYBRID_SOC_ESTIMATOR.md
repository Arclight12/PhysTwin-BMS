# Merged dataset pipeline — Hybrid SOC Estimator

The PyBaMM SOC dataset pipeline from `Arclight12/Hybrid_soc_Estimator` (archived/merged 2026-12-26) now lives here so battery data generation and the digital-twin training code share one repo.

## What was moved

- `config.py` — dataset generation/preprocessing config (must stay at repo root: modules import `from config import ...`)
- `data_pipeline/` — `build_dataset.py`, simulation (healthy/degraded), preprocessing (filtering, scaling, sequence building, splitting), generation
- `requirements.txt` — added `joblib>=1.5.0` (upstream pipeline was authored against `pybamm>=25.12.2`; this repo currently pins `pybamm>=24.1`, verify compatibility before a full run)

## Usage (from repo root)

```bash
python -B -m data_pipeline.build_dataset --num-healthy 2 --num-degraded 2   # smoke test
python -B -m data_pipeline.build_dataset                                     # full 75 + 75
```

Outputs: `datasets/raw/*.npz`, `datasets/raw/metadata.csv`, `datasets/processed/{X,y}_{train,val,test}.npy`.

## Next cleanup

- Reconcile `config.py` with `configs/config.yaml` so there is one source of truth for simulation settings.
- Decide whether `data_pipeline` should feed `scripts/generate_synthetic_data.py` directly.
