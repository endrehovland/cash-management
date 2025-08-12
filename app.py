# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 19:30:57 2025

@author: endre
"""

# Streamlit Cashflow Dashboard for Forecasting Outputs
# ----------------------------------------------------
# How to run (Windows / venv):
#   1) pip install streamlit plotly pandas
#   2) streamlit run app.py
#   3) In the sidebar, point to your outputs folder (default: ./outputs)

from dateutil.relativedelta import relativedelta
import os
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ---- Formatting helpers (Norwegian thousands separator, 0 decimals) ----
def no_fmt_series(s):
    # handle NaN, round, then format like "1 234 567"
    return (
        s.astype(float).fillna(0)
         .round(0)
         .map(lambda x: f"{x:,.0f}".replace(",", " ").replace(".", ","))
    )

def show_money_df_no(df, index_col, cols):
    cols = [c for c in cols if c in df.columns]
    view = df.copy()
    for c in cols:
        if c != index_col and c in view.columns:
            view[c] = no_fmt_series(view[c])
    st.dataframe(view[cols].set_index(index_col), use_container_width=True)


st.set_page_config(page_title="Cashflow Dashboard", layout="wide")
st.title("💧 Cashflow Forecast — Dashboard")

# --- Sidebar: configuration ---
outputs_dir = st.sidebar.text_input("Outputs folder", value="outputs")
outputs_dir = Path(outputs_dir)

st.sidebar.markdown("---")
show_hedge = st.sidebar.checkbox("Show Hedge P&L overlay", value=True)
show_ops_split = st.sidebar.checkbox("Show operations vs. hedge split in table", value=True)
fx_forwards_path = st.sidebar.text_input("FX forwards CSV (for hedge ratios)", value="nordequip_fx_forwards.csv")



# --- Helpers ---
def read_csv_safe(path: Path) -> pd.DataFrame | None:
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as e:
        st.warning(f"Could not read {path.name}: {e}")
    return None

# --- Load data ---
monthly = read_csv_safe(outputs_dir / "forecast_monthly.csv")
weekly = read_csv_safe(outputs_dir / "forecast_weekly_3m.csv")
quarterly = read_csv_safe(outputs_dir / "forecast_quarterly_3y.csv")
by_ccy = read_csv_safe(outputs_dir / "cash_in_by_currency.csv")

if monthly is None:
    st.info("👋 I couldn't find forecast files. Run forecasting.py first, or set the correct outputs folder in the sidebar.")
    st.stop()

# --- Parse dates ---
if "Month" in monthly.columns:
    monthly["Month"] = pd.to_datetime(monthly["Month"])    
if weekly is not None and "WeekStarting" in weekly.columns:
    weekly["WeekStarting"] = pd.to_datetime(weekly["WeekStarting"])    
if quarterly is not None and "Quarter" in quarterly.columns:
    quarterly["Quarter"] = pd.to_datetime(quarterly["Quarter"])    
if by_ccy is not None and "Month" in by_ccy.columns:
    by_ccy["Month"] = pd.to_datetime(by_ccy["Month"])    

# --- Date filters ---
min_m = pd.to_datetime(monthly["Month"]).min().to_pydatetime()
max_m = pd.to_datetime(monthly["Month"]).max().to_pydatetime()

# default end = min(max, min+11 months)
default_end = min(max_m, min_m + relativedelta(months=11))

start_m, end_m = st.slider(
    "Select month range",
    min_value=min_m,
    max_value=max_m,
    value=(min_m, default_end),
    format="YYYY-MM",
)

mask = (monthly["Month"] >= pd.Timestamp(start_m)) & (monthly["Month"] <= pd.Timestamp(end_m))
monthly_f = monthly.loc[mask].copy()


# --- KPIs ---
def fmt(x):
    try:
        return f"{x:,.0f} NOK"
    except Exception:
        return "-"

ending12 = monthly_f["EndingCash_NOK"].iloc[-1] if len(monthly_f) else np.nan
min_cash = monthly_f["EndingCash_NOK"].min()
worst_month = monthly_f.loc[monthly_f["NetCashFlow_Total_NOK"].idxmin()]["Month"] if "NetCashFlow_Total_NOK" in monthly_f.columns else monthly_f.loc[monthly_f["NetCashFlow_NOK"].idxmin()]["Month"]

kpi_cols = st.columns(3)
kpi_cols[0].metric("Ending cash (range end)", fmt(ending12))
kpi_cols[1].metric("Minimum cash in range", fmt(min_cash))
kpi_cols[2].metric("Worst cashflow month", worst_month.strftime("%Y-%m") if pd.notnull(worst_month) else "-")

st.markdown("---")

# --- Chart 1: Ending cash line ---
fig_cash = px.line(monthly_f, x="Month", y="EndingCash_NOK", title="Ending Cash — Selected Range")
st.plotly_chart(fig_cash, use_container_width=True)
fig_cash.update_yaxes(tickformat=",.0f")
fig_cash.update_traces(hovertemplate="%{x|%Y-%m}<br>%{y:,.0f} NOK")

# --- Chart 2: Cash-in/out composition ---
cols_present = [c for c in ["CashIn_NOK","OpCash_Spot_NOK","Hedge_PnL_NOK","COGS_Cash_NOK","Opex_Cash_NOK","Capex_Cash_NOK"] if c in monthly_f.columns]

left, right = st.columns([2,1])
if len(cols_present) >= 2:
    # Build stacked bars for inflows/outflows, plus optional hedge overlay
    base_cols = [c for c in ["OpCash_Spot_NOK","COGS_Cash_NOK","Opex_Cash_NOK","Capex_Cash_NOK"] if c in monthly_f.columns]
    fig_bar = go.Figure()
    # Inflows (ops)
    if "OpCash_Spot_NOK" in monthly_f.columns:
        fig_bar.add_trace(go.Bar(name="Cash In (Ops)", x=monthly_f["Month"], y=monthly_f["OpCash_Spot_NOK"]))
    elif "CashIn_NOK" in monthly_f.columns:
        fig_bar.add_trace(go.Bar(name="Cash In", x=monthly_f["Month"], y=monthly_f["CashIn_NOK"]))
    # Outflows
    for col, label in [("COGS_Cash_NOK","COGS"),("Opex_Cash_NOK","Opex"),("Capex_Cash_NOK","Capex")]:
        if col in monthly_f.columns:
            fig_bar.add_trace(go.Bar(name=f"Cash Out ({label})", x=monthly_f["Month"], y=-monthly_f[col]))
    # Hedge overlay
    if show_hedge and "Hedge_PnL_NOK" in monthly_f.columns:
        fig_bar.add_trace(go.Scatter(name="Hedge P&L", x=monthly_f["Month"], y=monthly_f["Hedge_PnL_NOK"], mode="lines+markers", yaxis="y2"))
        fig_bar.update_layout(yaxis2=dict(overlaying='y', side='right', showgrid=False, title="Hedge P&L"))
    fig_bar.update_layout(barmode='relative', title="Monthly Cash In / Out (Ops split, Hedge overlay)", margin=dict(l=10,r=10,t=40,b=10))
    left.plotly_chart(fig_bar, use_container_width=True)

    # Table
    if show_ops_split:
        show_cols = [c for c in ["Month","OpCash_Spot_NOK","Hedge_PnL_NOK","CashIn_NOK","COGS_Cash_NOK","Opex_Cash_NOK","Capex_Cash_NOK","NetCashFlow_Operations_NOK","NetCashFlow_Total_NOK","EndingCash_NOK"] if c in monthly_f.columns]
        show_money_df_no(monthly_f, index_col="Month", cols=show_cols)
else:
    st.info("Expected columns not found in monthly data.")

st.markdown("---")

# --- Currency breakdown ---
if by_ccy is not None and len(by_ccy):
    st.subheader("Cash In by Currency — Ops vs Hedge")
    ccy_list = sorted(by_ccy["Currency"].unique())
    pick = st.multiselect("Currencies", options=ccy_list, default=ccy_list)
    by_ccy_f = by_ccy[by_ccy["Currency"].isin(pick)].copy()
    by_ccy_f = by_ccy_f.groupby(["Month","Currency"], as_index=False)[[c for c in by_ccy_f.columns if c not in ["Month","Currency"]]].sum()

    fig_ccy = px.bar(by_ccy_f, x="Month", y="OpCash_Spot_NOK", color="Currency", title="Operational Cash (Spot) by Currency", barmode="stack")
    fig_ccy.update_yaxes(tickformat=",.0f")
    fig_ccy.update_traces(hovertemplate="%{x|%Y-%m}<br>%{y:,.0f} NOK")
    st.plotly_chart(fig_ccy, use_container_width=True)

    if "Hedge_PnL_NOK" in by_ccy_f.columns:
        fig_ccy_hedge = px.line(by_ccy_f, x="Month", y="Hedge_PnL_NOK", color="Currency", title="Hedge P&L by Currency")
        st.plotly_chart(fig_ccy_hedge, use_container_width=True)

# --- Weekly view ---
if weekly is not None and len(weekly):
    st.subheader("Weekly (Next ~3 Months)")
    fig_w = px.line(weekly, x="WeekStarting", y="EndingCash_NOK", title="Weekly Ending Cash")
    st.plotly_chart(fig_w, use_container_width=True)
    wk_cols = ["WeekStarting","CashIn_NOK","CashOut_NOK","NetCashFlow_NOK","EndingCash_NOK"]
    show_money_df_no(weekly, index_col="WeekStarting", cols=wk_cols)

    

# --- Quarterly view ---
if quarterly is not None and len(quarterly):
    st.subheader("Quarterly (3 Years)")
    fig_q = px.bar(quarterly, x="Quarter", y="NetCashFlow_Total_NOK" if "NetCashFlow_Total_NOK" in quarterly.columns else "NetCashFlow_NOK", title="Quarterly Net Cash Flow")
    st.plotly_chart(fig_q, use_container_width=True)
    q_cols = [
    "Quarter","CashIn_NOK","COGS_Cash_NOK","Opex_Cash_NOK","Capex_Cash_NOK",
    "NetCashFlow_Total_NOK" if "NetCashFlow_Total_NOK" in quarterly.columns else "NetCashFlow_NOK",
    "EndingCash_NOK",
    ]
    show_money_df_no(quarterly, index_col="Quarter", cols=q_cols)

    
st.markdown("---")
st.subheader("🎛️ FX Shock Simulator (NOK/EUR or NOK/USD)")

fx_path_df = read_csv_safe(outputs_dir / "fx_path.csv")
fx_fwds_df = read_csv_safe(Path(fx_forwards_path))

if fx_path_df is None or by_ccy is None:
    st.info("Run the forecaster to create fx_path.csv and cash_in_by_currency.csv, then come back.")
else:
    fx_path_df["Month"] = pd.to_datetime(fx_path_df["Month"])
    by_ccy_base = by_ccy.copy()

    # Pair and direction
    pair = st.radio("FX pair", ["NOK/EUR", "NOK/USD"], horizontal=True)
    ccy = "EUR" if pair == "NOK/EUR" else "USD"
    direction = st.radio("Direction of +% shock", ["CCY stronger vs NOK (+%)", "NOK stronger vs CCY (+%)"], horizontal=True)
    sign = 1.0 if direction.startswith("CCY") else -1.0

    shock_pct = st.slider("Shock size (%)", min_value=-20.0, max_value=20.0, value=5.0, step=0.5)

    # Window
    min_m = fx_path_df["Month"].min().to_pydatetime()
    max_m = fx_path_df["Month"].max().to_pydatetime()
    default_end = min(max_m, min_m + relativedelta(months=11))
    s_m, e_m = st.slider("Shock window", min_value=min_m, max_value=max_m, value=(min_m, default_end), format="YYYY-MM")

    run = st.button("Apply FX Shock")

if run:
    spot_col = f"NOK_{ccy}"
    fx_map = fx_path_df.set_index("Month")[spot_col]

    ci = by_ccy_base[by_ccy_base["Currency"] == ccy].copy()
    ci["Month"] = pd.to_datetime(ci["Month"])
    ci["Spot0"] = ci["Month"].map(fx_map)
    ci["LocalNotional"] = ci["OpCash_Spot_NOK"] / ci["Spot0"].replace(0, np.nan)

    # Hedge params
    if fx_fwds_df is not None and not fx_fwds_df[fx_fwds_df["Currency"] == ccy].empty:
        row = fx_fwds_df[fx_fwds_df["Currency"] == ccy].iloc[0]
        hratio, fwd = float(row["HedgeRatio"]), float(row["AvgForwardRate"])
    else:
        hratio, fwd = 0.0, 0.0

    # Apply shock
    factor = 1.0 + (sign * shock_pct) / 100.0
    in_win = (ci["Month"] >= pd.Timestamp(s_m)) & (ci["Month"] <= pd.Timestamp(e_m))
    ci["Spot1"] = ci["Spot0"] * np.where(in_win, factor, 1.0)

    # Recompute ops cash and hedge P&L under the shock
    ci["OpCash_Spot_NOK_scn"] = ci["LocalNotional"] * ci["Spot1"]
    ci["Hedge_PnL_NOK_scn"]   = (ci["LocalNotional"] * hratio) * (fwd - ci["Spot1"])

    # Merge scenario back into all-currency table
    by_ccy_scn = by_ccy_base.merge(
        ci[["Month","Currency","OpCash_Spot_NOK_scn","Hedge_PnL_NOK_scn"]],
        on=["Month","Currency"], how="left"
    )
    by_ccy_scn["OpCash_Spot_NOK"] = by_ccy_scn["OpCash_Spot_NOK_scn"].fillna(by_ccy_scn["OpCash_Spot_NOK"])
    by_ccy_scn["Hedge_PnL_NOK"]   = by_ccy_scn["Hedge_PnL_NOK_scn"].fillna(by_ccy_scn["Hedge_PnL_NOK"])
    by_ccy_scn.drop(columns=["OpCash_Spot_NOK_scn","Hedge_PnL_NOK_scn"], inplace=True)

    # Roll up and rebuild monthly totals/ending cash
    agg = by_ccy_scn.groupby("Month", as_index=False)[["OpCash_Spot_NOK","Hedge_PnL_NOK"]].sum()
    monthly_scn = monthly.merge(agg, on="Month", suffixes=("","_SCN"), how="left")
    monthly_scn["OpCash_Spot_NOK"] = monthly_scn["OpCash_Spot_NOK_SCN"].fillna(monthly_scn["OpCash_Spot_NOK"])
    monthly_scn["Hedge_PnL_NOK"]   = monthly_scn["Hedge_PnL_NOK_SCN"].fillna(monthly_scn["Hedge_PnL_NOK"])
    monthly_scn.drop(columns=["OpCash_Spot_NOK_SCN","Hedge_PnL_NOK_SCN"], inplace=True)

    monthly_scn["CashIn_NOK"] = monthly_scn["OpCash_Spot_NOK"] + monthly_scn["Hedge_PnL_NOK"]
    monthly_scn["NetCashFlow_Operations_NOK"] = (
        monthly_scn["OpCash_Spot_NOK"]
        - monthly_scn["COGS_Cash_NOK"]
        - monthly_scn["Opex_Cash_NOK"]
        - monthly_scn["Capex_Cash_NOK"]
    )
    # Fallback if your monthly doesn’t have _Total column yet
    if "NetCashFlow_Total_NOK" not in monthly.columns:
        monthly["NetCashFlow_Total_NOK"] = (
            monthly.get("NetCashFlow_Operations_NOK", 0)
            + monthly.get("Hedge_PnL_NOK", 0)
        )
    monthly_scn["NetCashFlow_Total_NOK"] = (
        monthly_scn["NetCashFlow_Operations_NOK"] + monthly_scn["Hedge_PnL_NOK"]
    )

    base_start = float(monthly["EndingCash_NOK"].iloc[0] - monthly["NetCashFlow_Total_NOK"].iloc[0])
    monthly_scn["EndingCash_NOK"] = base_start + monthly_scn["NetCashFlow_Total_NOK"].cumsum()

    st.success(f"Applied {shock_pct:+.1f}% to {pair} ({direction}) from {pd.Timestamp(s_m):%Y-%m} to {pd.Timestamp(e_m):%Y-%m}.")

    # Chart with a unique key
    fig = px.line(
        pd.DataFrame({"Month": monthly["Month"], "Base": monthly["EndingCash_NOK"], "Scenario": monthly_scn["EndingCash_NOK"]}),
        x="Month", y=["Base","Scenario"], title="Ending Cash — Base vs Scenario"
    )
    st.plotly_chart(fig, use_container_width=True, key="fx_shock_chart_main")

    # Δ table for the selected window — define the mask here
    show_range_mask = (monthly["Month"] >= pd.Timestamp(s_m)) & (monthly["Month"] <= pd.Timestamp(e_m))
    delta_df = pd.DataFrame({
    "Month": monthly.loc[show_range_mask, "Month"],
    "Δ Cash In": (monthly_scn["CashIn_NOK"] - monthly["CashIn_NOK"]).loc[show_range_mask],
    "Δ Hedge P&L": (monthly_scn["Hedge_PnL_NOK"] - monthly["Hedge_PnL_NOK"]).loc[show_range_mask],
    "Δ Net Cash Flow": (monthly_scn["NetCashFlow_Total_NOK"] - monthly["NetCashFlow_Total_NOK"]).loc[show_range_mask],
    "Δ Ending Cash": (monthly_scn["EndingCash_NOK"] - monthly["EndingCash_NOK"]).loc[show_range_mask],
    })
    show_money_df_no(delta_df, index_col="Month", cols=list(delta_df.columns))




     


st.caption("Tip: Pin this app next to your editor. Re-run the Python forecaster, then click 'Rerun' in Streamlit to refresh charts.")
