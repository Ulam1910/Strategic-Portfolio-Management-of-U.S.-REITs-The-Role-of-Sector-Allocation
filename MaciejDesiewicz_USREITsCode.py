import math
import os
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# =========================
# Config
# =========================

HORIZON_MONTHS = 240
START_MONTH = "1994-01"  # first cohort start (YYYY-MM)

FILE_MAP = {
    "Residential": r"C:\Users\mdesi\OneDrive\US REITs Project\data\Residential.xlsx",
    "Retail": r"C:\Users\mdesi\OneDrive\US REITs Project\data\Retail.xlsx",
    "Office": r"C:\Users\mdesi\OneDrive\US REITs Project\data\Office.xlsx",
    "Industrial": r"C:\Users\mdesi\OneDrive\US REITs Project\data\Industrial.xlsx",
    "Healthcare": r"C:\Users\mdesi\OneDrive\US REITs Project\data\HealthCare.xlsx",
    "Lodging": r"C:\Users\mdesi\OneDrive\US REITs Project\data\Lodging-Resorts.xlsx",
    "All_REITs": r"C:\Users\mdesi\OneDrive\US REITs Project\data\All-REITs.xlsx",
    "TB3MS": r"C:\Users\mdesi\OneDrive\US REITs Project\data\TB3MS.xlsx",
}

SUBSECTORS = ["Residential", "Retail", "Office", "Industrial", "Healthcare", "Lodging"]


STRATEGIES: Dict[str, Dict[str, float]] = {
    "ODCE_2025_adapted": {
        "Industrial": 0.35,
        "Residential": 0.28,
        "Office": 0.17,
        "Retail": 0.10,
        "Healthcare": 0.05,
        "Lodging": 0.05,
    },
    "ODCE_2015_office_heavy": {
        "Office": 0.40,
        "Residential": 0.25,
        "Retail": 0.18,
        "Industrial": 0.13,
        "Healthcare": 0.02,
        "Lodging": 0.02,
    },
    "NonTraded_peer_avg_adapted": {
        "Industrial": 0.41,
        "Residential": 0.28,
        "Retail": 0.06,
        "Office": 0.03,
        "Healthcare": 0.11,
        "Lodging": 0.11,
    },
    "Balanced_institutional_core": {
        "Residential": 0.20,
        "Retail": 0.20,
        "Office": 0.20,
        "Industrial": 0.20,
        "Healthcare": 0.10,
        "Lodging": 0.10,
    },
    "Industrial_Retail_barbell": {
        "Industrial": 0.60,
        "Retail": 0.30,
        "Healthcare": 0.05,
        "Office": 0.05,
        "Residential": 0.00,
        "Lodging": 0.00,
    },
}

EQUAL_WEIGHT = {k: 1 / len(SUBSECTORS) for k in SUBSECTORS}

# =========================
# Diagnostics toggles
# =========================

ENABLE_SANITY_CHECKS = True

RAISE_ON_NUMPY_OVERFLOW = False


# =========================
# IO helpers
# =========================

def load_nareit_total_return_xlsx(path: str, sheet_name: str = "Index Data") -> pd.Series:
    """
    Loads FTSE Nareit 'Index Data' spreadsheets and returns monthly total returns in DECIMALS.

    Works for:
    - Sector files (2-row header) -> typically header=[4,5]
    - All-REITs file (3-row header) -> typically header=[5,6,7]

    Handles merged/duplicate header cells by flattening and deduplicating column names.
    """

    def _read_with(header_rows):
        return pd.read_excel(path, sheet_name=sheet_name, header=header_rows)

    def _flatten_columns(cols) -> list[str]:
        out = []
        for c in cols:
            if isinstance(c, tuple):
                parts = []
                for p in c:
                    s = "" if pd.isna(p) else str(p).strip()
                    if s.lower().startswith("unnamed"):
                        s = ""
                    if s and s.lower() != "nan":
                        parts.append(s)
                name = " ".join(parts).strip()
                out.append(name if name else "Unnamed")
            else:
                s = "" if pd.isna(c) else str(c).strip()
                out.append(s if s else "Unnamed")
        return out

    def _dedupe(names: list[str]) -> list[str]:
        seen = {}
        out = []
        for n in names:
            base = n
            k = seen.get(base, 0)
            if k == 0:
                out.append(base)
            else:
                out.append(f"{base}.{k}")
            seen[base] = k + 1
        return out

    def _pick_best_date_column(df: pd.DataFrame) -> str:
        date_like = [c for c in df.columns if "date" in c.lower()]
        if not date_like:
            raise ValueError(f"Date column not found in {os.path.basename(path)}. Columns: {df.columns.tolist()[:30]}")

        best_col = None
        best_score = -1
        for c in date_like:
            ser = df[c]
            
            if isinstance(ser, pd.DataFrame):
                ser = ser.iloc[:, 0]
            dt = pd.to_datetime(ser, errors="coerce")
            score = int(dt.notna().sum())
            if score > best_score:
                best_score = score
                best_col = c

        if best_col is None or best_score <= 0:
            raise ValueError(f"Could not parse dates in {os.path.basename(path)} from columns {date_like}")
        return best_col

    def _find_total_return_column(df: pd.DataFrame) -> str:
        cols = df.columns.tolist()
        cols_l = [c.lower() for c in cols]

        # Prefer explicit 'Total Return (%)'
        for c, cl in zip(cols, cols_l):
            if "total" in cl and "return" in cl and "%" in cl:
                return c

        # Sector files sometimes flatten to "Total Return" (no %)
        for c, cl in zip(cols, cols_l):
            if "total" in cl and "return" in cl and "index" not in cl and "yield" not in cl:
                return c

        # All-REITs file: often "All REITs Total Return" (no %)
        for c, cl in zip(cols, cols_l):
            if "all reits" in cl and "total" in cl and "return" in cl and "index" not in cl:
                return c

        raise ValueError(
            f"Total Return column not found in {os.path.basename(path)}. Columns: {df.columns.tolist()[:40]}"
        )

    
    raw = None
    last_err = None
    for header_rows in ([4, 5], [5, 6, 7]):
        try:
            tmp = _read_with(header_rows)
            tmp.columns = _dedupe(_flatten_columns(tmp.columns))
            
            _ = _pick_best_date_column(tmp)
            _ = _find_total_return_column(tmp)
            raw = tmp
            break
        except Exception as e:
            last_err = e
            continue

    if raw is None:
        raise ValueError(f"Failed to parse {os.path.basename(path)} ({sheet_name}). Last error: {last_err}")

    date_col = _pick_best_date_column(raw)
    tr_col = _find_total_return_column(raw)

    dt = pd.to_datetime(raw[date_col], errors="coerce")
    ret_pct = pd.to_numeric(raw[tr_col], errors="coerce")

    df = pd.DataFrame({"date": dt, "ret_pct": ret_pct}).dropna(subset=["date", "ret_pct"])
    df["month"] = df["date"].dt.to_period("M")
    df["ret"] = df["ret_pct"] / 100.0  

    s = df.set_index("month")["ret"].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s





def load_tb3ms_monthly(path: str) -> pd.Series:
    """
    Loads FRED TB3MS from the 'Monthly' sheet.
    Converts annualized percent to monthly return: TB3MS / (100*12).
    Indexed by month Period.
    """
    df = pd.read_excel(path, sheet_name="Monthly")
    df["month"] = pd.to_datetime(df["observation_date"]).dt.to_period("M")
    df["rf"] = df["TB3MS"] / (100.0 * 12.0)
    s = df.set_index("month")["rf"].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s

def _fmt_pct(x: float, decimals: int = 2) -> str:
    if pd.isna(x):
        return ""
    return f"{x*100:.{decimals}f}%"

def _fmt_num(x: float, decimals: int = 3) -> str:
    if pd.isna(x):
        return ""
    return f"{x:.{decimals}f}"

def save_pretty_tables(summary: pd.DataFrame, out_dir: str) -> None:
    """
    Saves summary table in CSV + Excel + HTML with nicer formatting.
    NOTE: keeps your existing summary.csv untouched if you want; this is an extra.
    """
    
    pretty = summary.copy()

    
    numeric_cols = ["mean_cagr","p10_cagr","worst_max_dd","p10_max_dd","mean_sharpe","std_sharpe",
                    "pct_beat_all_reits","pct_beat_equal_weight"]
    for c in numeric_cols:
        pretty[c] = pd.to_numeric(pretty[c], errors="coerce")

    
    pretty["mean_cagr"] = pretty["mean_cagr"].map(lambda x: _fmt_pct(x, 2))
    pretty["p10_cagr"] = pretty["p10_cagr"].map(lambda x: _fmt_pct(x, 2))
    pretty["worst_max_dd"] = pretty["worst_max_dd"].map(lambda x: _fmt_pct(x, 1))
    pretty["p10_max_dd"] = pretty["p10_max_dd"].map(lambda x: _fmt_pct(x, 1))
    pretty["mean_sharpe"] = pretty["mean_sharpe"].map(lambda x: _fmt_num(x, 3))
    pretty["std_sharpe"] = pretty["std_sharpe"].map(lambda x: _fmt_num(x, 3))
    pretty["pct_beat_all_reits"] = pretty["pct_beat_all_reits"].map(lambda x: f"{x:.1f}%")
    pretty["pct_beat_equal_weight"] = pretty["pct_beat_equal_weight"].map(lambda x: f"{x:.1f}%")

    
    pretty.to_csv(os.path.join(out_dir, "strategy_summary_pretty.csv"), index=False)
    pretty.to_excel(os.path.join(out_dir, "strategy_summary_pretty.xlsx"), index=False)

    
    pretty.to_html(os.path.join(out_dir, "strategy_summary_pretty.html"), index=False)


def plot_cdf_of_cagr(cohort_results: pd.DataFrame, out_dir: str) -> None:
    """
    CDF plot of cohort CAGR by strategy.
    """
    plt.figure()
    for strat, g in cohort_results.groupby("strategy"):
        x = np.sort(g["cagr"].dropna().to_numpy(dtype=float))
        if len(x) == 0:
            continue
        y = np.arange(1, len(x) + 1) / len(x)
        plt.plot(x, y, label=strat)
    plt.xlabel("CAGR")
    plt.ylabel("Empirical CDF")
    plt.title("CDF of 20-year Cohort CAGR by Strategy")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "cdf_cagr_by_strategy.png"), dpi=200)
    plt.close()


def plot_boxplot_max_dd(cohort_results: pd.DataFrame, out_dir: str) -> None:
    """
    Boxplot of max drawdown distribution by strategy.
    """
    plt.figure()
    strategies = sorted(cohort_results["strategy"].unique())
    data = [cohort_results.loc[cohort_results["strategy"] == s, "max_dd"].dropna().to_numpy(dtype=float)
            for s in strategies]
    plt.boxplot(data, labels=strategies, vert=True)
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Max Drawdown")
    plt.title("Distribution of 20-year Cohort Max Drawdown by Strategy")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "boxplot_maxdd_by_strategy.png"), dpi=200)
    plt.close()


def plot_sharpe_mean_vs_std(summary: pd.DataFrame, out_dir: str) -> None:
    """
    Scatter: mean Sharpe vs std Sharpe across cohorts.
    """
    plt.figure()
    x = pd.to_numeric(summary["std_sharpe"], errors="coerce")
    y = pd.to_numeric(summary["mean_sharpe"], errors="coerce")
    plt.scatter(x, y)

    
    for _, row in summary.iterrows():
        sx = float(row["std_sharpe"])
        sy = float(row["mean_sharpe"])
        name = str(row["strategy"])
        if np.isfinite(sx) and np.isfinite(sy):
            plt.text(sx, sy, name, fontsize=8)

    plt.xlabel("Sharpe Std (across cohorts)")
    plt.ylabel("Sharpe Mean (across cohorts)")
    plt.title("Sharpe: Mean vs Dispersion by Strategy")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "sharpe_mean_vs_std.png"), dpi=200)
    plt.close()


# =========================
# Sanity checks
# =========================

def _stats_one(s: pd.Series) -> dict:
    s = s.dropna().astype(float)
    arr = s.to_numpy()
    return {
        "n": len(s),
        "min": float(np.min(arr)) if len(arr) else np.nan,
        "p1": float(np.quantile(arr, 0.01)) if len(arr) else np.nan,
        "p50": float(np.quantile(arr, 0.50)) if len(arr) else np.nan,
        "p99": float(np.quantile(arr, 0.99)) if len(arr) else np.nan,
        "max": float(np.max(arr)) if len(arr) else np.nan,
        "abs_gt_1": int(np.sum(np.abs(arr) > 1.0)),   
        "le_neg1": int(np.sum(arr <= -1.0)),          
        "nan": int(np.sum(np.isnan(arr))),
        "inf": int(np.sum(np.isinf(arr))),
    }

def sanity_check_master(df: pd.DataFrame, cols: list[str]) -> None:
    print("\n=== SANITY CHECKS (returns should be in decimals: e.g., 0.03 = +3%) ===")
    suspicious = []
    for c in cols:
        st = _stats_one(df[c])
        print(
            f"{c:12s} n={st['n']:4d} "
            f"min={st['min']:+.4f} p1={st['p1']:+.4f} p50={st['p50']:+.4f} p99={st['p99']:+.4f} max={st['max']:+.4f} "
            f"|r|>1={st['abs_gt_1']:3d} r<=-1={st['le_neg1']:3d}"
        )
        if st["abs_gt_1"] > 0 or st["le_neg1"] > 0 or st["inf"] > 0:
            suspicious.append(c)

    if suspicious:
        print("\n!!! Suspicious columns:", suspicious)
        print("This usually means: wrong Excel column OR returns still in percent units (e.g., 5 instead of 0.05).")

def print_first_extreme(df: pd.DataFrame, cols: list[str], threshold: float = 1.0) -> None:
    for c in cols:
        s = df[c].astype(float)
        mask = s.abs() > threshold
        if mask.any():
            idx = s.index[mask][0]
            print(f"\nFirst extreme month in {c}: {idx}  value={float(s.loc[idx]):+.6f}")
            print(df.loc[idx, cols])


# =========================
# Portfolio mechanics
# =========================

def buy_and_hold_portfolio_returns(returns: pd.DataFrame, weights: Dict[str, float]) -> pd.Series:
    """
    Buy-and-hold with drifting weights.
    returns: DataFrame of monthly returns with columns = asset names
    weights: initial weights summing to 1 (can include 0s)
    Output: portfolio monthly returns (decimal), same index as returns
    """
    cols = list(returns.columns)

    w = np.array([weights.get(c, 0.0) for c in cols], dtype=float)
    if not np.isclose(w.sum(), 1.0):
        raise ValueError(f"Weights must sum to 1.0, got {w.sum():.6f}")

    r = returns.to_numpy(dtype=float)

    sleeve_values = w.copy()  
    port_rets = np.empty(len(returns), dtype=float)

    prev_total = 1.0
    for t in range(len(returns)):
        sleeve_values *= (1.0 + r[t, :])
        total = sleeve_values.sum()
        port_rets[t] = total / prev_total - 1.0
        prev_total = total

    return pd.Series(port_rets, index=returns.index, name="port_ret")


def max_drawdown_from_returns(rets: pd.Series) -> float:
    wealth = (1.0 + rets).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1.0
    return float(dd.min())


def cagr_from_returns(rets: pd.Series, years: float = 20.0) -> float:
    ending = float((1.0 + rets).prod())
    return ending ** (1.0 / years) - 1.0


def sharpe_annualized(rets: pd.Series, rf: pd.Series) -> float:
    ex = (rets - rf).dropna()
    if len(ex) < 2:
        return np.nan
    mu = float(ex.mean())
    sd = float(ex.std(ddof=1))
    if sd == 0.0:
        return np.nan
    return (mu / sd) * math.sqrt(12.0)


# =========================
# Cohort engine
# =========================

@dataclass
class CohortResult:
    start: pd.Period
    end: pd.Period
    cagr: float
    max_dd: float
    sharpe: float


def run_cohort_for_strategy(
    data: pd.DataFrame,
    start_month: pd.Period,
    horizon_months: int,
    strategy_weights: Dict[str, float],
) -> CohortResult:
    window = data.loc[start_month:].head(horizon_months)
    if len(window) != horizon_months:
        raise ValueError("Insufficient data for this cohort window.")

    port_rets = buy_and_hold_portfolio_returns(window[SUBSECTORS], strategy_weights)

    cagr = cagr_from_returns(port_rets, years=horizon_months / 12.0)
    max_dd = max_drawdown_from_returns(port_rets)
    sh = sharpe_annualized(port_rets, window["rf"])

    end_month = window.index[-1]
    return CohortResult(start=start_month, end=end_month, cagr=cagr, max_dd=max_dd, sharpe=sh)


# =========================
# Main backtest
# =========================

def build_master_dataframe() -> pd.DataFrame:
    series = {}

    for sec in SUBSECTORS:
        series[sec] = load_nareit_total_return_xlsx(FILE_MAP[sec])

    series["All_REITs"] = load_nareit_total_return_xlsx(FILE_MAP["All_REITs"])
    series["rf"] = load_tb3ms_monthly(FILE_MAP["TB3MS"])

    df = pd.concat(series, axis=1).sort_index()
    df = df.dropna()

    if not isinstance(df.index, pd.PeriodIndex):
        df.index = df.index.to_period("M")

    return df


def compute_equal_weight_bh_returns(window: pd.DataFrame) -> pd.Series:
    return buy_and_hold_portfolio_returns(window[SUBSECTORS], EQUAL_WEIGHT)


def main():
    
    old_np_err = None
    if RAISE_ON_NUMPY_OVERFLOW:
        old_np_err = np.seterr(over="raise", invalid="raise", divide="raise")

    try:
        df = build_master_dataframe()

        out_path = r"C:\Users\mdesi\OneDrive\US REITs Project\outputs"
        os.makedirs(out_path, exist_ok=True)

        if ENABLE_SANITY_CHECKS:
            sanity_check_master(df, SUBSECTORS + ["All_REITs", "rf"])
            print_first_extreme(df, SUBSECTORS + ["All_REITs"], threshold=1.0)

        first = pd.Period(START_MONTH, freq="M")
        last_data_month = df.index.max()
        last_start = last_data_month - (HORIZON_MONTHS - 1)
        cohort_starts = pd.period_range(first, last_start, freq="M")

        print(f"\nData months: {df.index.min()} -> {df.index.max()} ({len(df)} months)")
        print(f"Cohorts: {cohort_starts[0]} -> {cohort_starts[-1]} ({len(cohort_starts)} cohorts)")
        print(f"Horizon: {HORIZON_MONTHS} months; last cohort ends: {cohort_starts[-1] + (HORIZON_MONTHS - 1)}")

        rows = []

        for strat_name, w in STRATEGIES.items():
            for start in cohort_starts:
                window = df.loc[start:].head(HORIZON_MONTHS)

                # Strategy metrics
                res = run_cohort_for_strategy(df, start, HORIZON_MONTHS, w)

                # Benchmarks (CAGR compare)
                all_reits_cagr = cagr_from_returns(window["All_REITs"], years=HORIZON_MONTHS / 12.0)
                eq_rets = compute_equal_weight_bh_returns(window)
                eq_cagr = cagr_from_returns(eq_rets, years=HORIZON_MONTHS / 12.0)

                rows.append({
                    "strategy": strat_name,
                    "start": res.start,
                    "end": res.end,
                    "cagr": res.cagr,
                    "max_dd": res.max_dd,
                    "sharpe": res.sharpe,
                    "beat_all_reits": res.cagr > all_reits_cagr,
                    "beat_equal_weight": res.cagr > eq_cagr,
                })

        cohort_results = pd.DataFrame(rows)

        summary = (
            cohort_results
            .groupby("strategy")
            .agg(
                mean_cagr=("cagr", "mean"),
                p10_cagr=("cagr", lambda x: x.quantile(0.10)),
                worst_max_dd=("max_dd", "min"),
                p10_max_dd=("max_dd", lambda x: x.quantile(0.10)),
                mean_sharpe=("sharpe", "mean"),
                std_sharpe=("sharpe", "std"),
                pct_beat_all_reits=("beat_all_reits", "mean"),
                pct_beat_equal_weight=("beat_equal_weight", "mean"),
            )
            .reset_index()
        )

        summary["pct_beat_all_reits"] *= 100.0
        summary["pct_beat_equal_weight"] *= 100.0

        # Tables + Plots (final outputs)
        # =========================
        # Summary tables
        save_pretty_tables(summary, out_path)

        # Plots
        plot_cdf_of_cagr(cohort_results, out_path)
        plot_boxplot_max_dd(cohort_results, out_path)
        plot_sharpe_mean_vs_std(summary, out_path)

        with pd.option_context("display.max_columns", None, "display.width", 140):
            print("\n=== Strategy Summary (raw) ===")
            print(summary.sort_values("mean_cagr", ascending=False))

        out_path = r"C:\Users\mdesi\OneDrive\US REITs Project\outputs"
        os.makedirs(out_path, exist_ok=True)
        cohort_results.to_csv(os.path.join(out_path, "cohort_results.csv"), index=False)
        summary.to_csv(os.path.join(out_path, "strategy_summary.csv"), index=False)
        print(f"\nSaved: {os.path.join(out_path, 'cohort_results.csv')}")
        print(f"Saved: {os.path.join(out_path, 'strategy_summary.csv')}")

    finally:
        if old_np_err is not None:
            np.seterr(**old_np_err)


if __name__ == "__main__":
    main()


out_path = r"C:\Users\mdesi\OneDrive\US REITs Project\outputs"
os.makedirs(out_path, exist_ok=True)

print("\nSaved extra outputs:")
print(f"- {os.path.join(out_path, 'strategy_summary_pretty.xlsx')}")
print(f"- {os.path.join(out_path, 'strategy_summary_pretty.html')}")
print(f"- {os.path.join(out_path, 'cdf_cagr_by_strategy.png')}")
print(f"- {os.path.join(out_path, 'boxplot_maxdd_by_strategy.png')}")
print(f"- {os.path.join(out_path, 'sharpe_mean_vs_std.png')}")


