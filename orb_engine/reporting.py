"""Performance metrics summary and equity curve plotting."""
import math
import os
from typing import Dict
import pandas as pd
import matplotlib.pyplot as plt

from .config import STRATEGIES, ACCOUNT_SIZE


def compute_summary_table(
    trades_by_config: Dict[str, pd.DataFrame],
    daily_pnl_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute spec metrics: Trades, Net P&L, Win Rate, Initial-Stop Hits, Max DD, Sharpe."""
    rows = []
    for cid in STRATEGIES:
        tdf = trades_by_config[cid]
        executed = tdf[tdf["status"].isin(["STOPPED", "CLOSED"])]
        n_trades = len(executed)
        net_pnl = float(executed["pnl"].sum()) if n_trades > 0 else 0.0
        win_rate = float((executed["pnl"] > 0).mean() * 100.0) if n_trades > 0 else 0.0
        init_stop_hits = float((executed["exit_reason"] == "stop").mean() * 100.0) if n_trades > 0 else 0.0

        # Max DD & Sharpe from daily P&L
        if cid in daily_pnl_df.columns and len(daily_pnl_df) > 0:
            dpnl = daily_pnl_df[cid].astype(float)
            cum = dpnl.cumsum()
            running_max = cum.cummax()
            dd = cum - running_max
            max_dd = float(dd.min())
            std = float(dpnl.std(ddof=1)) if len(dpnl) > 1 else 0.0
            sharpe = (float(dpnl.mean()) / std) * math.sqrt(252) if std > 0 else 0.0
        else:
            max_dd = 0.0
            sharpe = 0.0

        rows.append(
            {
                "Config": cid,
                "Desk Key": STRATEGIES[cid].desk_key,
                "Picks": len(tdf),
                "Trades": n_trades,
                "Net P&L ($)": round(net_pnl, 2),
                "Win Rate (%)": round(win_rate, 1),
                "Init-Stop Hits (%)": round(init_stop_hits, 1),
                "Max DD ($)": round(max_dd, 2),
                "Sharpe": round(sharpe, 2),
            }
        )
    return pd.DataFrame(rows)


def print_performance_indicators(summary: pd.DataFrame) -> None:
    """Print P&L and risk-performance indicators for each configuration."""
    print("\n=== ORB Performance Indicators ===")
    for _, row in summary.iterrows():
        print(
            f"{row['Config']} ({row['Desk Key']}) | "
            f"Picks: {int(row['Picks'])} | Trades: {int(row['Trades'])} | "
            f"Net P&L: ${float(row['Net P&L ($)']):.2f} | "
            f"Win Rate: {float(row['Win Rate (%)']):.2f}% | "
            f"Initial-Stop Hits: {float(row['Init-Stop Hits (%)']):.2f}% | "
            f"Max DD: ${float(row['Max DD ($)']):.2f} | "
            f"Sharpe: {float(row['Sharpe']):.2f}"
        )


def plot_equity_curves(equity_df: pd.DataFrame, out_path: str) -> None:
    """Plot clean, uncluttered equity curves for all 6 configurations."""
    if equity_df.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5.5))
    dates = pd.to_datetime(equity_df["date"])

    styles = {
        "L1": ("#1f77b4", "-", 2.0),
        "L2": ("#ff7f0e", "-", 2.0),
        "L3": ("#2ca02c", "-", 2.0),
        "L1-V1": ("#1f77b4", "--", 1.8),
        "L2-V2": ("#ff7f0e", "--", 1.8),
        "L3-V2": ("#2ca02c", "--", 1.8),
    }

    for cid in STRATEGIES:
        if cid in equity_df.columns:
            color, ls, lw = styles[cid]
            ax.plot(dates, equity_df[cid], label=f"{cid} ({STRATEGIES[cid].desk_key})", color=color, linestyle=ls, linewidth=lw)

    ax.axhline(ACCOUNT_SIZE, color="gray", linestyle=":", linewidth=1.0, alpha=0.8)
    ax.set_title("ORB Strategies (L1–L3 & V1/V2 Variations) — Equity Curves (QQQ Sample)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Session Date")
    ax.set_ylabel("Account Equity ($)")
    ax.legend(loc="best", frameon=True, fontsize=9)
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
