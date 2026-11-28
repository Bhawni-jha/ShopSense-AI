# ShopSense AI

ShopSense AI is a Streamlit dashboard for retail analytics, customer segmentation, and product recommendations. It analyzes the Online Retail dataset and includes a dark/light theme toggle.

## Features

- Dashboard with customer, product, order, and revenue metrics
- Customer analytics with K-Means segments and customer filters
- Product sales analytics and product search
- Similar-product recommendations based on purchasing patterns
- Dark and light display modes

## Run locally

From the project directory, create and activate a virtual environment in PowerShell, install the dependencies, and start the app:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The app loads the processed retail and customer-segment data from `data/processed/` and the recommendation model from `models/`. Keep these paths intact when running the app.

## Project layout

```text
app.py                  Streamlit application
data/
  processed/            Cleaned retail, RFM, and customer-segment data
  raw/                  Original Online Retail workbook
models/                 Saved clustering and recommendation models
outputs/                Generated analysis charts
src/                    Data cleaning and analysis scripts
requirements.txt        Python dependencies
```

The dataset is the Online Retail dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail).
