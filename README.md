# Soil Analysis Dashboard

This project combines two soil prediction models into a single Streamlit dashboard:

1. **Multi‑modal soil moisture prediction** (GRU + attention) using sensor data.
2. **Hyperspectral CNN** for Total Organic Carbon (TOC) prediction from soil spectra.

## Features
- Predict soil moisture at 20 cm depth from time‑series sensor data.
- Predict TOC from a single soil spectrum (2041 bands, 405–2445 nm).
- Switch between models via a sidebar.

## Requirements
Install dependencies:
```bash
pip install -r requirements.txt