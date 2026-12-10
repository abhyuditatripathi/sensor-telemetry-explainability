# Multi-Sensor Telemetry Classification & Explainability

A compact pipeline for **multi-sensor time-series classification with permutation feature attribution**, inspired by the **SHIELD Lab**'s work on explainable sensor AI and wearable health monitoring.

## Overview
- Simulates 25-channel sensor telemetry sequences (analogous to wearable/IoT multi-sensor streams).
- Trains an MLP classifier with stratified 5-fold cross-validation and computes **permutation feature importance** to identify which sensor channels drive predictions.

## Usage
```bash
pip install -r requirements.txt
python sensor_explain.py
```

## Author
Abhyudita Tripathi — B.Tech Chemical Engineering, IIT Kharagpur (2025–2029) | [GitHub](https://github.com/ART001-coder)
