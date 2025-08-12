from __future__ import annotations# -*- coding: utf-8 -*-
"""
Created on Sun Aug 10 17:20:28 2025

@author: endre
"""

"""
Cashflow Forecast Engine — Starter Implementation
=================================================

Goal
----
A transparent, company‑specific cashflow forecaster you can sell: you feed company data + a config,
get forecasts for 3 months (weekly), 12 months (monthly), and 3 years (quarterly), including FX & hedging.

How to use (dev quickstart)
---------------------------
1) Prepare CSVs that match the schemas in the docstrings below (or adapt the loader).
2) Create a YAML config (see CONFIG_TEMPLATE at bottom). 
3) Run:
    python forecast_engine.py --actuals path/to/actuals.csv \
        --fx-forwards path/to/fx_forwards.csv --config path/to/company.yaml \
        --outdir ./outputs

Outputs: CSVs (monthly/weekly/quarterly) and a simple PNG chart for next 12 months.

Design
------
- DataLoader: validates and loads inputs.
- FXModel: builds FX paths + applies event adjustments.
- HedgeEngine: converts revenue cash collections with hedge vs. unhedged logic.
- Forecaster: ties together revenue, costs, working capital timing, and assembles views.
- Everything is documented and unit-testable. Keep it boring & explicit.

Dependencies
------------
Python 3.10+, pandas, numpy, pyyaml, matplotlib, python-dateutil
"""


import argparse
import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml
from dateutil.relativedelta import relativedelta
import matplotlib.pyplot as plt


# -----------------------------
# Schemas (documented)
# -----------------------------
ACTUALS_SCHEMA = {
    "Month": "YYYY-MM",
    "Revenue_NOK": "float (accrual basis, home currency)",
    "COGS_NOK": "float",
    "Opex_NOK": "float",
    "Capex_NOK": "float",
    "AR_End_NOK": "float",
    "AP_End_NOK": "float",
    "NOK_EUR": "float (NOK per EUR)",
    "NOK_USD": "float (NOK per USD)",
    "NOK_CNY": "float (NOK per CNY)",
}

FX_FORWARDS_SCHEMA = {
    "Currency": "e.g., EUR, USD, CNY",
    "HedgeRatio": "0..1 fraction of exposure hedged",
    "AvgForwardRate": "forward NOK/CCY rate to apply to hedged portion",
    "Tenor_Months": "int, not yet used in base logic but kept for clarity",
}

# Optional, if you want to inject geopolitical events programmatically
FX_EVENTS_SCHEMA = {
    "Event": "name",
    "CurrencyImpact": "free text",
    "Probability": "0..1 (informational)",
    "Timeframe": "e.g., 'Q2-Q3 2025' or '2026'",
    "Adjustment_vs_Base": "e.g., '+3%', '±1.5% monthly' (qualitative)",
}


# -----------------------------
# Config dataclasses
# -----------------------------
@dataclass
class CurrencyMix:
    # Share of *invoiced revenue* denominated by currency
    NOK: float = 0.15
    EUR: float = 0.45
    USD: float = 0.30
    CNY: float = 0.10

    def as_dict(self) -> Dict[str, float]:
        return dataclasses.asdict(self)


@dataclass
class WorkingCapital:
    # Collection and payment curves map accrual in month t 
    # into cash payments in t, t+1, ... as fractions summing to 1.
    collection_curve: List[float] = dataclasses.field(default_factory=lambda: [0.50, 0.35, 0.10, 0.05])
    payment_curve: List[float] = dataclasses.field(default_factory=lambda: [0.60, 0.40])


@dataclass
class FXDrift:
    EUR: float = 0.001   # monthly drift (e.g., +0.1%/m)
    USD: float = 0.001
    CNY: float = 0.0005


@dataclass
class FXEvents:
    # Simple multiplicative adjustments by date windows
    eur_q2q3_2025_strength_pct: float = 0.03
    usd_q4_2025_volatility_sd: float = 0.015  # extra noise SD
    cny_2026_strength_pct: float = 0.02


@dataclass
class ForecastHorizon:
    years: int = 3


@dataclass
class CostAssumptions:
    # Opex/Capex inflation vs. 2024 means
    annual_inflation: float = 0.03


@dataclass
class ForecastConfig:
    base_cash_start: float = 450_000_000.0
    yoy_revenue_growth: float = 0.06
    currency_mix: CurrencyMix = field(default_factory=CurrencyMix)
    working_capital: WorkingCapital = field(default_factory=WorkingCapital)
    fx_drift: FXDrift = field(default_factory=FXDrift)
    fx_events: FXEvents = field(default_factory=FXEvents)
    horizon: ForecastHorizon = field(default_factory=ForecastHorizon)
    cost_assumptions: CostAssumptions = field(default_factory=CostAssumptions)



# -----------------------------
# Data loading & utilities
# -----------------------------
class DataLoader:
    def __init__(self, actuals_csv: Path, fx_forwards_csv: Path):
        self.actuals_csv = Path(actuals_csv)
        self.fx_forwards_csv = Path(fx_forwards_csv)

    def load(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        act = pd.read_csv(self.actuals_csv)
        fx_forwards = pd.read_csv(self.fx_forwards_csv)
        # Basic parsing & checks
        act["Month"] = pd.to_datetime(act["Month"], format="%Y-%m")
        required_cols = set(ACTUALS_SCHEMA.keys())
        missing = required_cols - set(act.columns)
        if missing:
            raise ValueError(f"Actuals missing columns: {missing}")
        req_fx_cols = set(FX_FORWARDS_SCHEMA.keys())
        missing_fx = req_fx_cols - set(fx_forwards.columns)
        if missing_fx:
            raise ValueError(f"FX forwards missing columns: {missing_fx}")
        return act, fx_forwards


def month_range(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="MS")


# -----------------------------
# FX model (paths + event adjustments)
# -----------------------------
class FXModel:
    def __init__(self, last_spot: Dict[str, float], cfg: ForecastConfig):
        self.last_spot = last_spot
        self.cfg = cfg

    def build_path(self, start_month: pd.Timestamp, months: int) -> pd.DataFrame:
        # add +3 month buffer for collection tails
        total_months = months + 3
        idx = pd.date_range(start_month, start_month + relativedelta(months=total_months - 1), freq="MS")
        df = pd.DataFrame({"Month": idx})
        for ccy in ("EUR", "USD", "CNY"):
            drift = getattr(self.cfg.fx_drift, ccy)
            level = self.last_spot[ccy]
            path = []
            for _m in idx:
                shock = np.random.normal(0, 0.003)  # ~0.3% monthly base vol
                level = max(0.0001, level * (1 + drift + shock))
                path.append(level)
            df[f"NOK_{ccy}"] = path
        df = self.apply_events(df)
        return df

    def apply_events(self, df: pd.DataFrame) -> pd.DataFrame:
        # EUR +3% in Q2-Q3 2025
        mask = (df["Month"] >= pd.Timestamp(2025, 4, 1)) & (df["Month"] <= pd.Timestamp(2025, 9, 1))
        df.loc[mask, "NOK_EUR"] *= (1 + self.cfg.fx_events.eur_q2q3_2025_strength_pct)
        # USD extra volatility in Q4 2025
        mask = (df["Month"] >= pd.Timestamp(2025, 10, 1)) & (df["Month"] <= pd.Timestamp(2025, 12, 1))
        df.loc[mask, "NOK_USD"] *= (1 + np.random.normal(0, self.cfg.fx_events.usd_q4_2025_volatility_sd, mask.sum()))
        # CNY +2% in 2026
        mask = df["Month"].dt.year.eq(2026)
        df.loc[mask, "NOK_CNY"] *= (1 + self.cfg.fx_events.cny_2026_strength_pct)
        return df


# -----------------------------
# Hedging logic & cash collections
# -----------------------------
class HedgeEngine:
    def __init__(self, fx_forwards: pd.DataFrame):
        self.hedge = {r.Currency: {"ratio": float(r.HedgeRatio), "fwd": float(r.AvgForwardRate)}
                      for _, r in fx_forwards.iterrows()}

    def convert_collections(self, rev_ccy: pd.DataFrame, fx_path: pd.DataFrame,
                            last_spot: dict, collection_curve: list) -> pd.DataFrame:
        rows = []
        for _, r in rev_ccy.iterrows():
            invoice_month = r["Month"]
            ccy = r["Currency"]
            nok_equiv = r["Revenue_ccy_equiv"]

            hratio = self.hedge.get(ccy, {}).get("ratio", 0.0)
            fwd = self.hedge.get(ccy, {}).get("fwd", float("nan"))
            last_sp = last_spot.get(ccy, float("nan"))

            for k, pct in enumerate(collection_curve):
                pay_month = (invoice_month + relativedelta(months=k)).replace(day=1)

                if ccy == "NOK":
                    op_spot = nok_equiv * pct   # already NOK
                    hedge_pnl = 0.0
                else:
                    # Reverse to local cc y using last spot to get a notional amount
                    local_ccy = nok_equiv / last_sp

                    # Spot rate at payment month
                    spot_col = f"NOK_{ccy}"
                    spot_pay = float(fx_path.loc[fx_path["Month"] == pay_month, spot_col].values[0])

                    # Operational cash as if all converted at spot
                    op_spot = (local_ccy * spot_pay) * pct

                    # Hedge P&L = hedged notional * (forward - spot)
                    hedge_pnl = (local_ccy * hratio) * (fwd - spot_pay) * pct

                rows.append({
                    "Month": pay_month,
                    "Currency": ccy,
                    "OpCash_Spot_NOK": op_spot,
                    "Hedge_PnL_NOK": hedge_pnl,
                    "CashIn_NOK": op_spot + hedge_pnl
                })

        out = (pd.DataFrame(rows)
               .groupby(["Month", "Currency"], as_index=False)[["OpCash_Spot_NOK","Hedge_PnL_NOK","CashIn_NOK"]]
               .sum())
        return out



# -----------------------------
# Forecaster
# -----------------------------
class Forecaster:
    def __init__(self, actuals: pd.DataFrame, cfg: ForecastConfig, fx_forwards: pd.DataFrame):
        self.actuals = actuals.copy()
        self.cfg = cfg
        self.fx_forwards = fx_forwards
        self._prepare_baselines()

    def _prepare_baselines(self):
        self.actuals["MonthNum"] = self.actuals["Month"].dt.month
        seas = self.actuals.groupby("MonthNum")["Revenue_NOK"].mean()
        seas = seas / seas.mean()
        seas = seas.reindex(range(1, 13)).fillna(1.0)
        self.seasonality = seas
        self.cogs_ratio = (self.actuals["COGS_NOK"] / self.actuals["Revenue_NOK"]).clip(0.45, 0.65).mean()
        self.opex_mean_2024 = self.actuals.loc[self.actuals["Month"].dt.year == 2024, "Opex_NOK"].mean()
        self.capex_mean_2024 = self.actuals.loc[self.actuals["Month"].dt.year == 2024, "Capex_NOK"].mean()
        last = self.actuals.sort_values("Month").iloc[-1]
        self.last_spot = {"EUR": float(last["NOK_EUR"]), "USD": float(last["NOK_USD"]), "CNY": float(last["NOK_CNY"]) }
        self.base_revenue_2024 = self.actuals.loc[self.actuals["Month"].dt.year == 2024, "Revenue_NOK"].mean()

    def forecast(self) -> dict[str, pd.DataFrame]:
    # 1) Define horizon
        start_month = (self.actuals["Month"].max() + relativedelta(months=1)).replace(day=1)
        months_main = pd.date_range(
        start_month,
        start_month + relativedelta(years=self.cfg.horizon.years, months=-1),
        freq="MS",
    )

    # 2) FX path (with event adjustments and buffer handled inside FXModel)
        fx_model = FXModel(self.last_spot, self.cfg)
        fx_path = fx_model.build_path(start_month, months=len(months_main))

    # 3) Revenue (accrual) and currency split
        rev = self._revenue_forecast(months_main)
        rev_ccy = self._split_by_currency(rev)

    # 4) Cash collections with FX + hedging (also returns ops vs hedge split)
        hedge = HedgeEngine(self.fx_forwards)
        cash_in = hedge.convert_collections(
        rev_ccy=rev_ccy,
        fx_path=fx_path,
        last_spot=self.last_spot,
        collection_curve=self.cfg.working_capital.collection_curve,
    )  # columns: Month, Currency, OpCash_Spot_NOK, Hedge_PnL_NOK, CashIn_NOK

    # 5) Costs (accrual → cash timing)
        costs = self._costs_accrual(rev)
        cogs_cash = self._payments_schedule(
        months_index=costs["Month"],
        series=costs["COGS_Accrual_NOK"],
        curve=self.cfg.working_capital.payment_curve,
        colname="COGS_Cash_NOK",
        )
        opex_cash = self._payments_schedule(
        months_index=costs["Month"],
        series=costs["Opex_Accrual_NOK"],
        curve=[1.0],
        colname="Opex_Cash_NOK",
        )
        capex_cash = self._payments_schedule(
        months_index=costs["Month"],
        series=costs["Capex_Accrual_NOK"],
        curve=[0.5, 0.5],
        colname="Capex_Cash_NOK",
        )

    # 6) Assemble monthly
        monthly = pd.DataFrame({"Month": months_main})
        cash_merge = (
        cash_in.groupby("Month", as_index=False)[["OpCash_Spot_NOK", "Hedge_PnL_NOK", "CashIn_NOK"]]
        .sum()
        )
        monthly = monthly.merge(cash_merge, on="Month", how="left")
        for df in (cogs_cash, opex_cash, capex_cash):
            monthly = monthly.merge(df, on="Month", how="left")
            monthly.fillna(0, inplace=True)

    # Ensure totals and split columns
        monthly["CashIn_NOK"] = monthly["OpCash_Spot_NOK"] + monthly["Hedge_PnL_NOK"]
        monthly["NetCashFlow_Operations_NOK"] = (
        monthly["OpCash_Spot_NOK"]
        - monthly["COGS_Cash_NOK"]
        - monthly["Opex_Cash_NOK"]
        - monthly["Capex_Cash_NOK"]
        )
        monthly["NetCashFlow_Total_NOK"] = (
        monthly["NetCashFlow_Operations_NOK"] + monthly["Hedge_PnL_NOK"]
        )
        monthly["EndingCash_NOK"] = self.cfg.base_cash_start + monthly["NetCashFlow_Total_NOK"].cumsum()

    # 7) Weekly (next ~3 months)
        weekly = self._weekly_from_monthly(monthly.head(3))

    # 8) Quarterly (3 years)
        q = monthly.copy()
        q["Quarter"] = q["Month"].dt.to_period("Q").dt.to_timestamp()
        quarterly = q.groupby("Quarter", as_index=False).agg({
        "CashIn_NOK": "sum",
        "COGS_Cash_NOK": "sum",
        "Opex_Cash_NOK": "sum",
        "Capex_Cash_NOK": "sum",
        "NetCashFlow_Total_NOK": "sum",
        })
        quarterly["EndingCash_NOK"] = self.cfg.base_cash_start + quarterly["NetCashFlow_Total_NOK"].cumsum()

    # 9) Return everything needed for saving/inspection
        return {
        "monthly": monthly,
        "weekly": weekly,
        "quarterly": quarterly,
        "fx_path": fx_path,
        "cash_in_by_currency": cash_in,  # Month/Currency/OpCash_Spot_NOK/Hedge_PnL_NOK/CashIn_NOK
        }
    

    
   

    # ----- internals -----
    def _revenue_forecast(self, months_main: pd.DatetimeIndex) -> pd.DataFrame:
        rows = []
        for m in months_main:
            years_after_2024 = m.year - 2024
            trend = (1 + self.cfg.yoy_revenue_growth) ** years_after_2024
            seas = float(self.seasonality.loc[m.month])
            noise = np.random.uniform(0.98, 1.02)
            revenue = self.base_revenue_2024 * trend * seas * noise
            rows.append({"Month": m, "Revenue_Accrual_NOK": revenue})
        return pd.DataFrame(rows)

    def _split_by_currency(self, rev_df: pd.DataFrame) -> pd.DataFrame:
        mix = self.cfg.currency_mix.as_dict()
        rows = []
        for _i, r in rev_df.iterrows():
            for ccy, share in mix.items():
                rows.append({"Month": r["Month"], "Currency": ccy, "Revenue_ccy_equiv": r["Revenue_Accrual_NOK"] * share})
        return pd.DataFrame(rows)

    def _costs_accrual(self, rev_df: pd.DataFrame) -> pd.DataFrame:
        costs = rev_df[["Month"]].copy()
        costs["COGS_Accrual_NOK"] = rev_df["Revenue_Accrual_NOK"] * self.cogs_ratio
        # Inflate opex/capex relative to 2024 means
        inflation = self.cfg.cost_assumptions.annual_inflation
        costs["Opex_Accrual_NOK"] = self.opex_mean_2024 * ((1 + inflation) ** (costs["Month"].dt.year - 2024))
        costs["Capex_Accrual_NOK"] = self.capex_mean_2024 * ((1 + inflation) ** (costs["Month"].dt.year - 2024))
        return costs

    def _payments_schedule(self, months_index: pd.Series, series: pd.Series, curve: List[float], colname: str) -> pd.DataFrame:
        pay_index = pd.date_range(months_index.min(), months_index.max() + relativedelta(months=len(curve)-1), freq="MS")
        pay = pd.DataFrame({"Month": pay_index, colname: 0.0})
        for i, m in enumerate(months_index):
            val = float(series.iloc[i])
            for k, pct in enumerate(curve):
                pay_m = (m + relativedelta(months=k)).replace(day=1)
                pay.loc[pay["Month"] == pay_m, colname] += val * pct
        return pay

    def _weekly_from_monthly(self, monthly_first_3: pd.DataFrame) -> pd.DataFrame:
        rows = []

        for _i, r in monthly_first_3.iterrows():
        # Total cash-in for the month: prefer explicit column, else derive from components
            if "CashIn_NOK" in monthly_first_3.columns:
                cash_in = float(r["CashIn_NOK"])
            else:
                op = float(r.get("OpCash_Spot_NOK", 0.0))
                hedge = float(r.get("Hedge_PnL_NOK", 0.0))
                cash_in = op + hedge

        cash_out = float(
            r.get("COGS_Cash_NOK", 0.0)
            + r.get("Opex_Cash_NOK", 0.0)
            + r.get("Capex_Cash_NOK", 0.0)
        )

        for w in range(4):  # simple 4-week split
            week_start = (pd.Timestamp(r["Month"]).to_pydatetime() + relativedelta(days=7 * w)).date()
            rows.append({
                "WeekStarting": week_start,
                "CashIn_NOK":  cash_in / 4.0,
                "CashOut_NOK": cash_out / 4.0,
                "Month": r["Month"],
            })

        weekly = pd.DataFrame(rows)
        weekly["NetCashFlow_NOK"] = weekly["CashIn_NOK"] - weekly["CashOut_NOK"]
        weekly["EndingCash_NOK"] = self.cfg.base_cash_start + weekly.groupby("Month")["NetCashFlow_NOK"].cumsum()
        return weekly



# -----------------------------
# CLI & run
# -----------------------------

def load_config(path: Path) -> ForecastConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    # Merge YAML into dataclasses (explicit mapping keeps it readable & safe)
    cfg = ForecastConfig(
        base_cash_start=float(raw.get("base_cash_start", 450_000_000)),
        yoy_revenue_growth=float(raw.get("yoy_revenue_growth", 0.06)),
        currency_mix=CurrencyMix(**raw.get("currency_mix", {})),
        working_capital=WorkingCapital(**raw.get("working_capital", {})),
        fx_drift=FXDrift(**raw.get("fx_drift", {})),
        fx_events=FXEvents(**raw.get("fx_events", {})),
        horizon=ForecastHorizon(**raw.get("horizon", {})),
        cost_assumptions=CostAssumptions(**raw.get("cost_assumptions", {})),
    )
    return cfg


def run_engine(actuals_csv: Path, fx_forwards_csv: Path, config_yaml: Path, outdir: Path) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Load inputs & config
    actuals, fx_forwards = DataLoader(actuals_csv, fx_forwards_csv).load()
    cfg = load_config(config_yaml)

    # Build engine and run forecast
    engine = Forecaster(actuals, cfg, fx_forwards)
    result = engine.forecast()

    # Unpack results
    monthly   = result["monthly"].copy()
    weekly    = result["weekly"].copy()
    quarterly = result["quarterly"].copy()
    cash_in_by_ccy = result["cash_in_by_currency"].copy()  # Month / Currency / OpCash_Spot_NOK / Hedge_PnL_NOK / CashIn_NOK
    fx_path   = result["fx_path"].copy() 
    
    # Save outputs
    monthly.to_csv(outdir / "forecast_monthly.csv", index=False)
    weekly.to_csv(outdir / "forecast_weekly_3m.csv", index=False)
    quarterly.to_csv(outdir / "forecast_quarterly_3y.csv", index=False)
    cash_in_by_ccy.to_csv(outdir / "cash_in_by_currency.csv", index=False)
    fx_path.to_csv(outdir / "fx_path.csv", index=False)  # <— add this
    

    # Quick chart
    plt.figure()
    plot_df = monthly.head(12)
    plt.plot(plot_df["Month"], plot_df["EndingCash_NOK"])
    plt.title("Ending Cash (Next 12 Months)")
    plt.xlabel("Month")
    plt.ylabel("NOK")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(outdir / "ending_cash_12m.png", dpi=160)

    print(f"Wrote outputs to: {outdir.resolve()}")



# -----------------------------
# Example YAML template (copy to company.yaml)
# -----------------------------
CONFIG_TEMPLATE = """
# Company-specific knobs. Fill this out per client.
base_cash_start: 450000000

yoy_revenue_growth: 0.06  # base trend (applied on 2024 mean revenue)

currency_mix:
  NOK: 0.15
  EUR: 0.45
  USD: 0.30
  CNY: 0.10

working_capital:
  collection_curve: [0.5, 0.35, 0.1, 0.05]
  payment_curve: [0.6, 0.4]

fx_drift:
  EUR: 0.001
  USD: 0.001
  CNY: 0.0005

fx_events:
  eur_q2q3_2025_strength_pct: 0.03
  usd_q4_2025_volatility_sd: 0.015
  cny_2026_strength_pct: 0.02

horizon:
  years: 3

cost_assumptions:
  annual_inflation: 0.03
"""


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cashflow Forecast Engine (Starter)")
    parser.add_argument("--actuals", required=True, type=Path, help="Path to actuals CSV")
    parser.add_argument("--fx-forwards", required=True, type=Path, help="Path to FX forwards CSV")
    parser.add_argument("--config", required=True, type=Path, help="Path to YAML config")
    parser.add_argument("--outdir", required=True, type=Path, help="Output directory")
    parser.add_argument("--emit-config-template", action="store_true", help="Print a YAML template to stdout and exit")
    args = parser.parse_args()

    if args.emit_config_template:
        print(CONFIG_TEMPLATE)
    else:
        run_engine(args.actuals, args.fx_forwards, args.config, args.outdir)
