# Edge-Based Anomaly Detection System

A lightweight, edge-deployable anomaly detection setup. This repo includes scripts for sensor data ingestion, Isolation Forest model training, and a dashboard for production monitoring.

## Contents
- `backend_integrated.py` — Backend services/glue logic
- `dashboard_production.py` — Dashboard app for monitoring
- `isolation forest model training.py` — Model training script (Isolation Forest)
- `new_sensor_readings.py` — Script for ingesting/streaming new sensor data

## Quick start
1. Create a Python virtual environment and install your dependencies.
2. Run the dashboard:
   - `python dashboard_production.py`

## Notes
- Update `.gitignore` if you have specific folders (e.g., data dumps) to exclude.
- Consider adding a `requirements.txt` or `pyproject.toml` so others can reproduce your environment.
