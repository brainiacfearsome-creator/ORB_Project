"""Core ORB trading engine: entry triggers, per-bar trailing stop, exits, and state rebuild."""
import math
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Optional, Tuple
import pandas as pd

from .config import StrategyConfig, ROUND_TRIP_COST_PER_SHARE
from .selection import SelectedPick


@dataclass
class TradeRecord:
    date: date
    strategy_id: str
    rank: int
    symbol: str
    side: str                       # "Long" or "Short"
    relvol: float
    atr: float
    adv20: Optional[float]
    or_high: float
    or_low: float
    entry_level: float
    init_stop: float
    stop: float                     # current active stop (or level hit)
    status: str = "WAITING"         # WAITING, OPEN, STOPPED, CLOSED
    entry_time: Optional[str] = None
    entry: Optional[float] = None
    shares: int = 0
    exit_time: Optional[str] = None
    exit: Optional[float] = None
    exit_reason: Optional[str] = None  # stop / trail / close / time
    pnl: float = 0.0
    risk_usd: float = 0.0
    # Internal state for live / bar-by-bar tracking
    _r: float = 0.0
    _best: Optional[float] = None
    _entry_m: Optional[int] = None


@dataclass
class TradeEvent:
    date: date
    strategy_id: str
    timestamp: str
    symbol: str
    event_type: str  # "ENTRY" or "EXIT"
    side: str
    price: float
    shares: int
    reason: str = ""
    pnl: float = 0.0


def _minute_to_str(m: int) -> str:
    total_min = 9 * 60 + 30 + m
    return f"{total_min // 60:02d}:{total_min % 60:02d}"


def compute_next_stop(
    side: str,
    fill_price: float,
    init_stop: float,
    current_stop: float,
    best_price: float,
    r_val: float,
    trigger_r: float,
    distance_r: float,
) -> float:
    """
    Compute the stop level for the upcoming bar using `best_price` from all previously closed bars.
    Stop only tightens (never loosens).
    """
    if side == "Long":
        if (best_price - fill_price) >= (trigger_r * r_val) - 1e-12:
            candidate = max(init_stop, best_price - distance_r * r_val)
            return max(current_stop, candidate)
        return current_stop
    else:
        if (fill_price - best_price) >= (trigger_r * r_val) - 1e-12:
            candidate = min(init_stop, best_price + distance_r * r_val)
            return min(current_stop, candidate)
        return current_stop


def simulate_pick_day(
    session_date: date,
    config: StrategyConfig,
    pick: SelectedPick,
    symbol_bars: pd.DataFrame,
    up_to_m: Optional[int] = None,
) -> Tuple[TradeRecord, List[TradeEvent]]:
    """
    Simulate a single picked symbol for one session (or up to minute `up_to_m` for mid-session rebuild).
    Strictly follows the per-bar entry, stop-loss, trailing stop, and time/EOD exit rules.
    """
    rec = TradeRecord(
        date=session_date,
        strategy_id=config.strategy_id,
        rank=pick.rank,
        symbol=pick.symbol,
        side=pick.side,
        relvol=pick.relvol,
        atr=pick.atr14,
        adv20=pick.adv20,
        or_high=pick.or_high,
        or_low=pick.or_low,
        entry_level=pick.entry_level,
        init_stop=pick.init_stop,
        stop=pick.init_stop,
    )
    events: List[TradeEvent] = []

    max_m = config.exit_minute_idx if up_to_m is None else min(up_to_m, config.exit_minute_idx)
    bars = symbol_bars[(symbol_bars["m"] >= config.or_minutes) & (symbol_bars["m"] <= max_m)].sort_values("m")

    side_mult = 1.0 if pick.side == "Long" else -1.0
    last_bar_close: Optional[float] = None
    last_bar_m: Optional[int] = None

    for row in bars.itertuples(index=False):
        m = int(row.m)
        o, h, l, c = float(row.open), float(row.high), float(row.low), float(row.close)
        last_bar_close = c
        last_bar_m = m

        # 1. Check entry if WAITING
        if rec.status == "WAITING":
            triggered = (h >= rec.entry_level) if pick.side == "Long" else (l <= rec.entry_level)
            if not triggered:
                continue

            fill_price = max(rec.entry_level, o) if pick.side == "Long" else min(rec.entry_level, o)
            r_val = (fill_price - rec.init_stop) if pick.side == "Long" else (rec.init_stop - fill_price)

            # Validity check: if R <= 0 at fill, skip trade
            if r_val <= 0:
                break

            shares = math.floor(config.position_size_usd / fill_price)
            if shares <= 0:
                break

            rec.status = "OPEN"
            rec.entry_time = _minute_to_str(m)
            rec.entry = fill_price
            rec.shares = shares
            rec._r = r_val
            rec._best = fill_price
            rec._entry_m = m
            rec.stop = rec.init_stop
            rec.risk_usd = shares * r_val

            events.append(
                TradeEvent(
                    date=session_date,
                    strategy_id=config.strategy_id,
                    timestamp=rec.entry_time,
                    symbol=rec.symbol,
                    event_type="ENTRY",
                    side=rec.side,
                    price=fill_price,
                    shares=shares,
                )
            )

            # Entry bar stop check: ONLY initial stop applies, NO gap-through check
            stopped_on_entry = (l <= rec.init_stop) if pick.side == "Long" else (h >= rec.init_stop)
            if stopped_on_entry:
                exit_price = rec.init_stop
                pnl = side_mult * (exit_price - fill_price) * shares - shares * ROUND_TRIP_COST_PER_SHARE
                rec.exit_time = _minute_to_str(m)
                rec.exit = exit_price
                rec.exit_reason = "stop"
                rec.status = "STOPPED"
                rec.pnl = pnl
                events.append(
                    TradeEvent(
                        date=session_date,
                        strategy_id=config.strategy_id,
                        timestamp=rec.exit_time,
                        symbol=rec.symbol,
                        event_type="EXIT",
                        side=rec.side,
                        price=exit_price,
                        shares=shares,
                        reason="stop",
                        pnl=pnl,
                    )
                )
                break

            # Not exited on entry bar -> update best with entry bar's high/low
            rec._best = max(rec._best, h) if pick.side == "Long" else min(rec._best, l)
            continue

        # 2. If OPEN (subsequent bar after entry)
        if rec.status == "OPEN":
            # Compute stop for THIS bar from best of previously closed bars
            rec.stop = compute_next_stop(
                side=pick.side,
                fill_price=rec.entry,
                init_stop=rec.init_stop,
                current_stop=rec.stop,
                best_price=rec._best,
                r_val=rec._r,
                trigger_r=config.trail_trigger_r,
                distance_r=config.trail_distance_r,
            )

            exit_price: Optional[float] = None
            if pick.side == "Long":
                if o <= rec.stop:
                    exit_price = o          # Gap through
                elif l <= rec.stop:
                    exit_price = rec.stop   # Touch
            else:
                if o >= rec.stop:
                    exit_price = o          # Gap through
                elif h >= rec.stop:
                    exit_price = rec.stop   # Touch

            if exit_price is not None:
                is_worse_than_fill = (exit_price < rec.entry) if pick.side == "Long" else (exit_price > rec.entry)
                reason = "stop" if is_worse_than_fill else "trail"
                status = "STOPPED" if is_worse_than_fill else "CLOSED"
                pnl = side_mult * (exit_price - rec.entry) * rec.shares - rec.shares * ROUND_TRIP_COST_PER_SHARE

                rec.exit_time = _minute_to_str(m)
                rec.exit = exit_price
                rec.exit_reason = reason
                rec.status = status
                rec.pnl = pnl
                events.append(
                    TradeEvent(
                        date=session_date,
                        strategy_id=config.strategy_id,
                        timestamp=rec.exit_time,
                        symbol=rec.symbol,
                        event_type="EXIT",
                        side=rec.side,
                        price=exit_price,
                        shares=rec.shares,
                        reason=reason,
                        pnl=pnl,
                    )
                )
                break

            # Not exited -> update best with this bar's high/low
            rec._best = max(rec._best, h) if pick.side == "Long" else min(rec._best, l)

    # 3. End-of-window handling (time exit / EOD close, or mark-to-market if mid-session rebuild)
    if rec.status == "OPEN" and last_bar_close is not None:
        if up_to_m is None or up_to_m >= config.exit_minute_idx:
            exit_price = last_bar_close
            pnl = side_mult * (exit_price - rec.entry) * rec.shares - rec.shares * ROUND_TRIP_COST_PER_SHARE
            rec.exit_time = _minute_to_str(last_bar_m)
            rec.exit = exit_price
            rec.exit_reason = config.exit_reason_time
            rec.status = "CLOSED"
            rec.pnl = pnl
            events.append(
                TradeEvent(
                    date=session_date,
                    strategy_id=config.strategy_id,
                    timestamp=rec.exit_time,
                    symbol=rec.symbol,
                    event_type="EXIT",
                    side=rec.side,
                    price=exit_price,
                    shares=rec.shares,
                    reason=config.exit_reason_time,
                    pnl=pnl,
                )
            )
        else:
            # Mid-session mark-to-market P&L
            rec.pnl = side_mult * (last_bar_close - rec.entry) * rec.shares - rec.shares * ROUND_TRIP_COST_PER_SHARE

    return rec, events
