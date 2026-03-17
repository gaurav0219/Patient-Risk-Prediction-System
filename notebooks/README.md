# Notebooks

The production workflow lives in Python modules under `src/risk_prediction/` so the same code can be reused by training, API, and dashboard layers.

If you want an interactive notebook, run the training pipeline first and then open a notebook that imports:

- `src.risk_prediction.data`
- `src.risk_prediction.eda`
- `src.risk_prediction.predict`

This keeps the executable project logic in versionable modules rather than duplicating it in notebook cells.

