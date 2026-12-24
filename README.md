# Automated Data Analysis & Visualization Platform

A Streamlit web application to upload, clean, explore, visualize, preprocess, and export CSV/Excel datasets.

## Features

- **Upload**: Supports `.csv` (with UTF-8 / Windows-1256 / Latin-1 and delimiter fallbacks), `.xlsx`, and `.xls`.
- **Dashboard & Explorer**: Row/column counts, missing/duplicate metrics, dtype summary, and descriptive statistics.
- **Data Cleaning**: Missing value handling (`mean`, `median`, `mode`, `constant`, `drop`), duplicate removal, data type conversion with coercion warnings, and consistent IQR outlier detection/removal.
- **EDA**: Descriptive/numerical statistics, frequency distribution, validated group-by aggregation, correlation matrix, and relationship analysis (with high-cardinality guard).
- **Visualization**: Histogram, Bar Chart, Pie Chart, Box Plot, Scatter Plot, sorted Line Chart, and Correlation Heatmap (with `[-1, 1]` scale).
- **Preprocessing**: Missing-safe Label Encoding, guarded One-Hot Encoding, StandardScaler, and MinMaxScaler, with saved artifacts and sidebar **Undo / Reset**.
- **Export**: Cached CSV (UTF-8 BOM), Excel (limit-checked & timezone-safe), and full non-truncated text report downloads.

## Setup & Run

```bash
pip install -r requirements.txt
streamlit run main.py
```

## Project Structure

- `main.py` — Streamlit UI and session state management
- `data_upload.py` — CSV/Excel loading and dataset info
- `data_cleaning.py` — Missing values, duplicates, dtype conversion, and IQR outliers
- `eda.py` — Descriptive statistics, group-by, correlations, and crosstabs
- `visualization.py` — Plotly chart builders
- `preprocessing.py` — Encoding and feature scaling
- `export.py` — CSV, Excel, and text report exporters
