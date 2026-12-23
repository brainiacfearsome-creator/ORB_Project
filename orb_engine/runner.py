"""Multi-configuration ORB session runner and backtest orchestrator."""
import os
from dataclasses import asdict
from datetime import date
from typing import Dict, List, Optional
import pandas as pd

from .config import STRATEGIES, StrategyConfig, MIN_COMPLETE_BARS, ACCOUNT_SIZE
from .data_loader import (
    load_intraday_bars,
    load_adv20_csv,
    resolve_output_dir,
)
from .precompute import build_daily_session_stats, compute_baselines_for_date
from .selection import compute_opening_range, select_stocks_for_config
from .engine import simulate_pick_day, TradeRecord, TradeEvent
from .reporting import compute_summary_table, plot_equity_curves


TRADE_LOG_COLUMNS = [
    "date", "strategy_id", "rank", "symbol", "side", "relvol", "atr", "adv20",
    "or_high", "or_low", "entry_level", "init_stop", "stop", "status",
    "entry_time", "entry", "shares", "exit_time", "exit", "exit_reason",
    "pnl", "risk_usd",
]


def run_backtest(
    intraday_csv: str,
    output_dir: str = "output",
    universe_csv: Optional[str] = None,
    adv20_csv: Optional[str] = None,
    fallback_adv_from_bars: bool = False,
    configs: Optional[Dict[str, StrategyConfig]] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Run all 6 ORB configurations simultaneously on the provided 1-minute bar dataset.
    Writes per-config trade logs, rejected logs, event feeds, and equity curves to `output_dir`.
    """
    configs = configs or STRATEGIES
    output_dir = resolve_output_dir(output_dir)

    rth_df = load_intraday_bars(intraday_csv, universe_csv=universe_csv)
    external_adv = load_adv20_csv(adv20_csv) if adv20_csv else None
    daily_stats = build_daily_session_stats(rth_df)

    # Identify all trading dates in dataset
    all_dates: List[date] = sorted(rth_df["date"].unique())

    # Identify half-days (sessions where max bar count across all symbols < MIN_COMPLETE_BARS)
    session_max_bars = daily_stats.groupby("date")["bar_count"].max().to_dict()
    session_max_m = daily_stats.groupby("date")["max_m"].max().to_dict()

    all_trades: Dict[str, List[dict]] = {cid: [] for cid in configs}
    all_rejected: Dict[str, List[dict]] = {cid: [] for cid in configs}
    all_events: List[dict] = []
    daily_pnl_rows: List[dict] = []

    for session_date in all_dates:
        # Skip half-day / broken sessions (do not trade)
        if (
            session_max_bars.get(session_date, 0) < MIN_COMPLETE_BARS
            or session_max_m.get(session_date, -1) < 389
        ):
            continue

        baselines = compute_baselines_for_date(
            daily_stats=daily_stats,
            target_date=session_date,
            external_adv20=external_adv,
            fallback_adv_from_bars=fallback_adv_from_bars,
        )

        day_bars = rth_df[rth_df["date"] == session_date]
        symbols_today = sorted(day_bars["symbol"].unique().tolist())

        # Precompute opening ranges once per L (5 and 15)
        or_by_l = {
            5: compute_opening_range(day_bars, 5),
            15: compute_opening_range(day_bars, 15),
        }

        # Group today's bars by symbol for fast lookup
        bars_by_sym = {sym: grp for sym, grp in day_bars.groupby("symbol")}

        day_pnl_row = {"date": session_date}

        for cid, cfg in configs.items():
            picks, rejected = select_stocks_for_config(
                config=cfg,
                symbols_today=symbols_today,
                or_summaries=or_by_l[cfg.or_minutes],
                baselines=baselines,
            )

            for rej in rejected:
                all_rejected[cid].append(
                    {"date": session_date, "strategy_id": cid, "symbol": rej.symbol, "reason": rej.reason}
                )

            day_net_pnl = 0.0
            for pick in picks:
                rec, events = simulate_pick_day(
                    session_date=session_date,
                    config=cfg,
                    pick=pick,
                    symbol_bars=bars_by_sym[pick.symbol],
                )
                row_dict = {k: getattr(rec, k) for k in TRADE_LOG_COLUMNS}
                all_trades[cid].append(row_dict)
                if rec.status in ("STOPPED", "CLOSED"):
                    day_net_pnl += rec.pnl
                for ev in events:
                    all_events.append(asdict(ev))

            day_pnl_row[cid] = round(day_net_pnl, 2)

        daily_pnl_rows.append(day_pnl_row)

    # Save outputs
    results: Dict[str, pd.DataFrame] = {}
    for cid in configs:
        tdf = pd.DataFrame(all_trades[cid], columns=TRADE_LOG_COLUMNS)
        rdf = pd.DataFrame(all_rejected[cid], columns=["date", "strategy_id", "symbol", "reason"])
        tdf.to_csv(os.path.join(output_dir, f"trades_{configs[cid].desk_key}.csv"), index=False)
        rdf.to_csv(os.path.join(output_dir, f"rejected_{configs[cid].desk_key}.csv"), index=False)
        results[cid] = tdf

    events_df = pd.DataFrame(all_events)
    events_df.to_csv(os.path.join(output_dir, "event_feed.csv"), index=False)

    daily_pnl_df = pd.DataFrame(daily_pnl_rows)
    daily_pnl_df.to_csv(os.path.join(output_dir, "daily_pnl.csv"), index=False)

    # Build equity curves
    eq_df = daily_pnl_df.copy()
    for cid in configs:
        if cid in eq_df.columns:
            eq_df[cid] = ACCOUNT_SIZE + eq_df[cid].cumsum()
    eq_df.to_csv(os.path.join(output_dir, "equity_curves.csv"), index=False)
    summary_df = compute_summary_table(results, daily_pnl_df)
    summary_df.to_csv(os.path.join(output_dir, "summary.csv"), index=False)
    plot_equity_curves(eq_df, os.path.join(output_dir, "equity_curves.png"))

    return {
        "trades": results,
        "daily_pnl": daily_pnl_df,
        "equity_curves": eq_df,
        "events": events_df,
        "summary": summary_df,
    }
