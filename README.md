\# Cashflow Forecasting + Streamlit Dashboard



Config-driven cashflow forecaster (3m weekly, 12m monthly, 3y quarterly) with FX \& hedging,

plus a Streamlit dashboard and an FX Shock Simulator.



\## Features

\- Driver-based forecast using seasonality from actuals

\- AR/AP timing (collection/payment curves)

\- FX conversion + forward hedging (ops vs hedge split)

\- Outputs: monthly, weekly, quarterly CSVs + 12m ending cash chart

\- Streamlit dashboard with NOK/EUR \& NOK/USD shocks

\- Clean number formatting (tusenskilletegn, 0 decimals)



\## Quick start

```bash

python -m venv .venv

.\\.venv\\Scripts\\activate

pip install -r requirements.txt



\# Run a forecast (demo data in examples/)

python forecasting.py ^

&nbsp; --actuals ".\\examples\\example\_actuals.csv" ^

&nbsp; --fx-forwards ".\\examples\\example\_fx\_forwards.csv" ^

&nbsp; --config ".\\examples\\example\_config.yaml" ^

&nbsp; --outdir ".\\outputs"



\# Launch dashboard

streamlit run app.py



