"""Daily pre-computation before 09:30 ET using only complete past sessions."""
from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional
import pandas as pd

from .config import (
    ATR_LOOKBACK,
    RELVOL_LOOKBACK,
    ADV_LOOKBACK,
    MIN_COMPLETE_BARS,
    MIN_HISTORY_SESSIONS,
    SPLIT_RATIO_THRESHOLD,
    SPLIT_LOOKBACK_SESSIONS,
)


@dataclass
class SymbolBaseline:
    symbol: str
    complete_sessions_count: int
    atr14: Optional[float]
    relvol_base_5: Optional[float]
    relvol_base_15: Optional[float]
    prev_close: Optional[float]
    adv20: Optional[float]
    split_flagged_hist: bool  # split detected in last 19 sessions


def build_daily_session_stats(rth_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate RTH 1-min bars into per-(symbol, date) daily statistics:
    open, high, low, close, volume, bar_count, or5_vol, or15_vol, is_complete.
    """
    df = rth_df.copy()
    df["vol_or5"] = df["volume"].where(df["m"] < 5, 0)
    df["vol_or15"] = df["volume"].where(df["m"] < 15, 0)

    daily = (
        df.groupby(["symbol", "date"], sort=True)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            bar_count=("close", "count"),
            max_m=("m", "max"),
            or5_vol=("vol_or5", "sum"),
            or15_vol=("vol_or15", "sum"),
        )
        .reset_index()
    )
    daily["is_complete"] = (daily["bar_count"] >= MIN_COMPLETE_BARS) & (daily["max_m"] >= 389)
    return daily


def compute_baselines_for_date(
    daily_stats: pd.DataFrame,
    target_date: date,
    external_adv20: Optional[Dict[tuple, float]] = None,
    fallback_adv_from_bars: bool = False,
) -> Dict[str, SymbolBaseline]:
    """
    Compute pre-09:30 baselines for `target_date` using ONLY complete past sessions (< target_date).
    """
    past = daily_stats[(daily_stats["date"] < target_date) & (daily_stats["is_complete"])].copy()
    baselines: Dict[str, SymbolBaseline] = {}

    for symbol, grp in past.groupby("symbol"):
        grp = grp.sort_values("date").reset_index(drop=True)
        n_complete = len(grp)

        if n_complete < MIN_HISTORY_SESSIONS:
            baselines[symbol] = SymbolBaseline(
                symbol=symbol,
                complete_sessions_count=n_complete,
                atr14=None,
                relvol_base_5=None,
                relvol_base_15=None,
                prev_close=float(grp["close"].iloc[-1]) if n_complete > 0 else None,
                adv20=None,
                split_flagged_hist=False,
            )
            continue

        # True Range for each session (using previous complete session's close)
        prev_closes = grp["close"].shift(1)
        tr = pd.concat(
            [
                grp["high"] - grp["low"],
                (grp["high"] - prev_closes).abs(),
                (grp["low"] - prev_closes).abs(),
            ],
            axis=1,
        ).max(axis=1)

        atr14 = float(tr.iloc[-ATR_LOOKBACK:].mean())
        relvol_base_5 = float(grp["or5_vol"].iloc[-RELVOL_LOOKBACK:].mean())
        relvol_base_15 = float(grp["or15_vol"].iloc[-RELVOL_LOOKBACK:].mean())
        prev_close = float(grp["close"].iloc[-1])

        # ADV20: prefer consolidated external feed; optional fallback for single-file local runs
        adv20 = None
        if external_adv20 is not None and (target_date, symbol) in external_adv20:
            adv20 = external_adv20[(target_date, symbol)]
        elif fallback_adv_from_bars:
            adv20 = float(grp["volume"].iloc[-ADV_LOOKBACK:].mean())

        # Split guard across last 19 sessions (ratio >= 1.8 in either direction)
        split_flagged = False
        recent = grp.iloc[-(SPLIT_LOOKBACK_SESSIONS + 1):]
        for i in range(1, len(recent)):
            pc = float(recent["close"].iloc[i - 1])
            op = float(recent["open"].iloc[i])
            if pc > 0 and op > 0:
                jump = max(pc / op, op / pc)
                if jump >= SPLIT_RATIO_THRESHOLD:
                    split_flagged = True
                    break

        baselines[symbol] = SymbolBaseline(
            symbol=symbol,
            complete_sessions_count=n_complete,
            atr14=atr14,
            relvol_base_5=relvol_base_5,
            relvol_base_15=relvol_base_15,
            prev_close=prev_close,
            adv20=adv20,
            split_flagged_hist=split_flagged,
        )

    return baselines


def check_today_split(prev_close: Optional[float], today_open: float) -> bool:
    """Check if today's open triggers the split guard (>= 1.8 ratio vs prev_close)."""
    if prev_close is None or prev_close <= 0 or today_open <= 0:
        return False
    return max(prev_close / today_open, today_open / prev_close) >= SPLIT_RATIO_THRESHOLD
