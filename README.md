# Astronaut Health Risk AI (NASA Space Apps Challenge Prototype)

Machine learning risk-classification prototype, evaluation CSVs, and Streamlit dashboard built for the **NASA Space Apps Challenge**.

> **Disclaimer:** This is an independent hackathon participant prototype — **not endorsed, certified, or deployed by NASA**. Trained model binary (`health_model.joblib`, 234.66 MB) and tokens are intentionally excluded from Git.

## Repository Structure
- `app.py`, `streamlit_app.py`, `astro_ai.py` — Application & ML inference scripts
- `astronaut_health_800_records.json`, `case01.csv`, `test.csv` — Synthetic/evaluation datasets
- `confusion_matrix.csv`, `test_confusion.csv`, `test_mistakes.csv`, `training_log.csv` — Saved evaluation logs
- `deploy/`, `frontend/`, `requirements.txt`, `go.bat` — Packaging & setup files

## Quick Start
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Status & License
**PROTOTYPE** · MIT License — see [LICENSE](./LICENSE).