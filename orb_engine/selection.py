"""Stock selection, filtering, ranking, and rejection logging at end of opening range."""
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import pandas as pd

from .config import StrategyConfig, MIN_HISTORY_SESSIONS
from .precompute import SymbolBaseline, check_today_split


@dataclass
class OpeningRangeSummary:
    symbol: str
    day_open: float
    or_open: float
    or_high: float
    or_low: float
    or_close: float
    or_volume: float


@dataclass
class SelectedPick:
    rank: int
    symbol: str
    side: str          # "Long" or "Short"
    relvol: float
    atr14: float
    adv20: Optional[float]
    or_high: float
    or_low: float
    entry_level: float
    init_stop: float


@dataclass
class RejectedSymbol:
    symbol: str
    reason: str


def compute_opening_range(bars_today: pd.DataFrame, or_minutes: int) -> Dict[str, OpeningRangeSummary]:
    """Compute opening-range OHLCV for each symbol using bars with m < or_minutes."""
    or_bars = bars_today[bars_today["m"] < or_minutes]
    summaries: Dict[str, OpeningRangeSummary] = {}

    for symbol, grp in or_bars.groupby("symbol"):
        grp = grp.sort_values("m")
        if grp.empty:
            continue
        summaries[symbol] = OpeningRangeSummary(
            symbol=symbol,
            day_open=float(grp["open"].iloc[0]),
            or_open=float(grp["open"].iloc[0]),
            or_high=float(grp["high"].max()),
            or_low=float(grp["low"].min()),
            or_close=float(grp["close"].iloc[-1]),
            or_volume=float(grp["volume"].sum()),
        )
    return summaries


def select_stocks_for_config(
    config: StrategyConfig,
    symbols_today: List[str],
    or_summaries: Dict[str, OpeningRangeSummary],
    baselines: Dict[str, SymbolBaseline],
) -> Tuple[List[SelectedPick], List[RejectedSymbol]]:
    """
    Run selection once at end of opening range for a single configuration.
    Returns (selected_picks, rejected_symbols).
    """
    candidates = []
    rejected: List[RejectedSymbol] = []

    for symbol in sorted(set(symbols_today)):
        or_s = or_summaries.get(symbol)
        if or_s is None:
            rejected.append(RejectedSymbol(symbol, "no bars during opening range"))
            continue

        base = baselines.get(symbol)
        if base is None or base.complete_sessions_count < MIN_HISTORY_SESSIONS:
            rejected.append(RejectedSymbol(symbol, "not enough history"))
            continue

        if base.split_flagged_hist or check_today_split(base.prev_close, or_s.day_open):
            rejected.append(RejectedSymbol(symbol, "split guard triggered"))
            continue

        # Direction / doji check
        if or_s.or_close > or_s.or_open:
            side = "Long"
        elif or_s.or_close < or_s.or_open:
            side = "Short"
        else:
            rejected.append(RejectedSymbol(symbol, "doji opening range"))
            continue

        # Price filters
        if not (or_s.day_open > config.min_day_open):
            rejected.append(
                RejectedSymbol(symbol, f"day open ${or_s.day_open:.2f} <= ${config.min_day_open:.2f}")
            )
            continue

        if not (or_s.or_close > config.min_or_close):
            rejected.append(
                RejectedSymbol(symbol, f"OR close ${or_s.or_close:.2f} <= ${config.min_or_close:.2f}")
            )
            continue

        # Previous close filter (L3, L3-V2)
        if config.min_prev_close is not None:
            if base.prev_close is None or not (base.prev_close > config.min_prev_close):
                pc_str = "None" if base.prev_close is None else f"${base.prev_close:.2f}"
                rejected.append(
                    RejectedSymbol(symbol, f"prev close {pc_str} <= ${config.min_prev_close:.2f}")
                )
                continue

        # ATR(14) filter
        atr_passed = (
            base.atr14 is not None
            and (
                base.atr14 >= config.min_atr14
                if config.min_atr14_inclusive
                else base.atr14 > config.min_atr14
            )
        )
        if not atr_passed:
            atr_str = "None" if base.atr14 is None else f"${base.atr14:.2f}"
            operator = ">=" if config.min_atr14_inclusive else ">"
            rejected.append(
                RejectedSymbol(symbol, f"ATR {atr_str} {operator} rule: ATR must be {operator} ${config.min_atr14:.2f}")
            )
            continue

        # ADV20 filter
        if config.min_adv20 is not None:
            if base.adv20 is None:
                rejected.append(RejectedSymbol(symbol, "no ADV data"))
                continue
            if base.adv20 < config.min_adv20:
                rejected.append(
                    RejectedSymbol(symbol, f"ADV20 {base.adv20:,.0f} < {config.min_adv20:,.0f}")
                )
                continue

        # RelVol calculation & filter
        rv_base = base.relvol_base_5 if config.or_minutes == 5 else base.relvol_base_15
        if rv_base is None or rv_base <= 0:
            rejected.append(RejectedSymbol(symbol, "RelVol baseline = 0"))
            continue

        relvol = or_s.or_volume / rv_base
        if relvol < config.min_relvol:
            rejected.append(
                RejectedSymbol(symbol, f"RelVol {relvol:.2f} < {config.min_relvol:.1f}")
            )
            continue

        # Compute entry_level and init_stop
        entry_level = or_s.or_high if side == "Long" else or_s.or_low
        if config.initial_stop_type == "range":
            init_stop = or_s.or_low if side == "Long" else or_s.or_high
        elif config.initial_stop_type == "midpoint":
            init_stop = (or_s.or_high + or_s.or_low) / 2.0
        else:
            raise ValueError(f"Unknown initial_stop_type: {config.initial_stop_type}")

        candidates.append(
            {
                "symbol": symbol,
                "side": side,
                "relvol": relvol,
                "atr14": base.atr14,
                "adv20": base.adv20,
                "or_high": or_s.or_high,
                "or_low": or_s.or_low,
                "entry_level": entry_level,
                "init_stop": init_stop,
            }
        )

    # Sort by RelVol descending (stable sort on symbol as tie-breaker)
    candidates.sort(key=lambda x: (-x["relvol"], x["symbol"]))

    picks: List[SelectedPick] = []
    for idx, c in enumerate(candidates, start=1):
        if idx <= config.max_positions:
            picks.append(
                SelectedPick(
                    rank=idx,
                    symbol=c["symbol"],
                    side=c["side"],
                    relvol=c["relvol"],
                    atr14=c["atr14"],
                    adv20=c["adv20"],
                    or_high=c["or_high"],
                    or_low=c["or_low"],
                    entry_level=c["entry_level"],
                    init_stop=c["init_stop"],
                )
            )
        else:
            rejected.append(
                RejectedSymbol(
                    c["symbol"],
                    f"RelVol rank #{idx} (top {config.max_positions} only)",
                )
            )

    return picks, rejected
