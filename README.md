# Predictive Forecasting of Care Load & Placement Demand
_Unified Mentor — Data Analytics Internship project._

Short-term forecasting of the number of unaccompanied children in HHS care, with
uncertainty bounds, to help the UAC Program scale shelters and staff **before** a
surge rather than after. The project covers an exploratory analysis, a written
research paper, and a live Streamlit dashboard.

Built by **Amrita Pandey** — Business / BI Analyst.

**Live dashboard:** (https://predictive-care-load-forecasting-hshutndhcu6mwwtkrgexsr.streamlit.app/)
**Research paper:** [`reports/UAC_Forecasting_Research_Paper.pdf`](reports/UAC_Forecasting_Research_Paper.pdf)

![Forecast preview](assets/exec_forecast.png)

---

## What the analysis found

- **The census is forecastable, but slow.** One day out, simple persistence is
  near-perfect (~0.2% error). Over one to two weeks, damped exponential smoothing
  (Holt) and ARIMA are the most accurate; machine-learning models add complexity
  without adding accuracy on a series this smooth.
- **From the current level of 2,484 (21 Dec 2025)**, the 14-day forecast is a gentle
  rise to about **2,517**, with a 95% range of roughly **2,380-2,650**.
- **The real value is the uncertainty range and early warning**, not the point
  estimate - the census barely moves day to day, so the forecast earns its keep when
  the series starts to leave its recent band.

---

## Two data issues, handled openly

1. **A hard regime change.** The care census fell from ~6,000-11,000 in 2023-24 to a
   stable ~2,000-2,500 from spring 2025, with daily intake down ~94%. Forecasting is
   therefore done on the **current regime only** (from March 2025); the old data would
   forecast far too high.
2. **Recycled flow columns.** The intake, CBP-custody and transfer columns repeat the
   same value-blocks across unrelated dates - **~52% of rows** share their triple with
   another date, while the care census differs every time. Those three columns are
   **excluded from modeling**; the care census and discharges are genuine and are what
   we forecast.

Both are documented in the paper and the dashboard rather than worked around quietly.

---

## Repository structure

```
predictive-care-load-forecasting/
├── app.py                     # Streamlit dashboard
├── requirements.txt           # dependencies (local + Streamlit Cloud)
├── .streamlit/config.toml     # theme
├── data/
│   ├── HHS_Unaccompanied_Alien_Children_Program.csv   # raw source
│   ├── daily_series.csv       # cleaned daily census + discharges
│   ├── observed.csv           # cleaned observed reporting data
│   └── backtest_metrics.csv   # precomputed walk-forward scores
├── analysis/
│   └── forecasting.py         # cleaning, validation, backtest, metrics
├── assets/                    # figures used in the paper / README
└── reports/
    ├── UAC_Forecasting_Research_Paper.pdf
    ├── UAC_Forecasting_Research_Paper.docx
    ├── UAC_Executive_Summary.pdf
    └── UAC_Executive_Summary.docx
```

---

## Run it locally

```bash
pip install -r requirements.txt

# launch the dashboard
streamlit run app.py

# (optional) reproduce the cleaning, backtest, and metrics
python analysis/forecasting.py
```

The dashboard opens at `http://localhost:8501`.

## Dashboard features

- **Forecast** - care-load forecast for a chosen horizon (7-30 days), overlay several
  models, with 80% / 95% confidence bands and point/interval read-outs.
- **Model comparison** - walk-forward backtest scores (MAE / MAPE) by model and horizon.
- **Discharge demand** - daily discharges with a 7-day average.
- **Data & scope** - the regime shift and the recycled-column issue.

Controls: forecast-horizon slider, model multiselect (scenario comparison), interval
toggles.

## A note on use

Forecasts are statistical estimates, not operational guarantees, and hold only while
the current regime holds. The intended use is as much an **early-warning monitor** -
flagging when the census leaves its recent band - as a number generator.

## Author

**Amrita Pandey** - GitHub: [@Amritapandey1](https://github.com/Amritapandey1)
