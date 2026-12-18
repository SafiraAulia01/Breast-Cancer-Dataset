# TUMOLYTICS — Breast Data Intelligence

An English-language Streamlit dashboard built around the paper and its Colab-generated research artifacts.

## Features
- Overview: study snapshot, selected measurements, and hold-out metrics.
- Data Explorer: interactive distributions, relationships, correlation matrix, data-quality checks, and CSV/Excel upload.
- Model Performance: seven-classifier nested-CV benchmark, hold-out ROC/calibration, three-zone framework, and clustering.
- Case Studio: single-case research estimate and batch scoring from CSV/Excel.
- Research Notes: methods, feature evidence, calibration comparison, and limitations.

## Upload your own data
**Data Explorer:** upload a CSV or Excel file containing all 30 WDBC feature columns. A diagnosis column is optional. Use original feature names such as `radius_mean`, `texture_worst`, and `concave points_mean`.

**Batch scoring:** open Case Studio → Batch upload and provide a CSV/Excel file containing:
- `texture_worst`
- `concave points_mean`
- `smoothness_worst`
- `radius_worst`
- `symmetry_worst`

Additional columns are retained in the downloadable result.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The model was serialized with the package versions recorded in `artifacts/config.json`. Keep the pinned versions aligned with those training versions when loading the `.joblib` files.

## Deploy to Streamlit Community Cloud
1. Upload the contents of this folder to a GitHub repository.
2. In Streamlit Community Cloud, create a new app.
3. Select the repository, branch, and `app.py` as the main file.
4. Deploy.

Keep the complete `artifacts/` directory in the repository.

## Research and safety note
This is an academic research prototype using the Wisconsin Diagnostic Breast Cancer (WDBC) benchmark. Model outputs are statistical estimates, not diagnoses. The three decision zones are dataset-specific, not clinical thresholds. The model has not undergone external clinical validation and must not be used to make individual healthcare decisions.


### Visual theme
The interface uses a soft pastel palette: baby blue and baby pink as primary colors, with lavender, mint, and warm cream accents. The layout and research functionality are unchanged.
