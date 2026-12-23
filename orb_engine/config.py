"""Parameter-driven configuration for all 6 ORB strategies."""
from dataclasses import dataclass
from typing import Optional, Dict

# Shared constants
ATR_LOOKBACK = 14
RELVOL_LOOKBACK = 14
ADV_LOOKBACK = 20
MIN_COMPLETE_BARS = 200
MIN_HISTORY_SESSIONS = 15
SPLIT_RATIO_THRESHOLD = 1.8
SPLIT_LOOKBACK_SESSIONS = 19  # last 19 sessions + today's open = 20 sessions
COMMISSION_PER_SHARE_SIDE = 0.0035
SLIPPAGE_PER_SHARE_SIDE = 0.01
ROUND_TRIP_COST_PER_SHARE = 2 * (COMMISSION_PER_SHARE_SIDE + SLIPPAGE_PER_SHARE_SIDE)  # $0.027
ACCOUNT_SIZE = 100_000.0


@dataclass(frozen=True)
class StrategyConfig:
    strategy_id: str
    desk_key: str
    name: str
    or_minutes: int               # L = 5 or 15
    min_relvol: float             # 1.0 or 2.5
    min_adv20: Optional[float]    # None or 5_000_000
    min_atr14: float              # 0.50 or 5.00
    min_prev_close: Optional[float]  # None or 50.0
    min_day_open: float           # 5.0
    min_or_close: float           # 50.0
    max_positions: int            # 20 or 10
    position_size_usd: float      # 5000 or 10000
    initial_stop_type: str        # "range" or "midpoint"
    trail_trigger_r: float        # T in R
    trail_distance_r: float       # D in R
    exit_minute_idx: int          # 389 (15:59 close) or 89 (10:59 close / 11:00 exit)
    exit_reason_time: str         # "close" or "time"
    account_size: float = ACCOUNT_SIZE
    min_atr14_inclusive: bool = False


STRATEGIES: Dict[str, StrategyConfig] = {
    "L1": StrategyConfig(
        strategy_id="L1",
        desk_key="orb5",
        name="5-min ORB",
        or_minutes=5,
        min_relvol=1.0,
        min_adv20=None,
        min_atr14=0.50,
        min_prev_close=None,
        min_day_open=5.0,
        min_or_close=50.0,
        max_positions=20,
        position_size_usd=5_000.0,
        initial_stop_type="range",
        trail_trigger_r=0.5,
        trail_distance_r=0.5,
        exit_minute_idx=389,
        exit_reason_time="close",
    ),
    "L2": StrategyConfig(
        strategy_id="L2",
        desk_key="orb15",
        name="15-min ORB",
        or_minutes=15,
        min_relvol=2.5,
        min_adv20=5_000_000.0,
        min_atr14=0.50,
        min_prev_close=None,
        min_day_open=5.0,
        min_or_close=50.0,
        max_positions=10,
        position_size_usd=10_000.0,
        initial_stop_type="range",
        trail_trigger_r=0.5,
        trail_distance_r=0.5,
        exit_minute_idx=389,
        exit_reason_time="close",
    ),
    "L3": StrategyConfig(
        strategy_id="L3",
        desk_key="orb5atr",
        name="5-min ATR ORB",
        or_minutes=5,
        min_relvol=1.0,
        min_adv20=5_000_000.0,
        min_atr14=5.00,
        min_atr14_inclusive=True,
        min_prev_close=50.0,
        min_day_open=5.0,
        min_or_close=50.0,
        max_positions=10,
        position_size_usd=10_000.0,
        initial_stop_type="range",
        trail_trigger_r=2.0,
        trail_distance_r=1.0,
        exit_minute_idx=389,
        exit_reason_time="close",
    ),
    "L1-V1": StrategyConfig(
        strategy_id="L1-V1",
        desk_key="orb5mid",
        name="5-min ORB, variation 1",
        or_minutes=5,
        min_relvol=1.0,
        min_adv20=None,
        min_atr14=0.50,
        min_prev_close=None,
        min_day_open=5.0,
        min_or_close=50.0,
        max_positions=20,
        position_size_usd=5_000.0,
        initial_stop_type="midpoint",
        trail_trigger_r=0.5,
        trail_distance_r=0.5,
        exit_minute_idx=89,
        exit_reason_time="time",
    ),
    "L2-V2": StrategyConfig(
        strategy_id="L2-V2",
        desk_key="orb15mid",
        name="15-min ORB, variation 2",
        or_minutes=15,
        min_relvol=2.5,
        min_adv20=5_000_000.0,
        min_atr14=0.50,
        min_prev_close=None,
        min_day_open=5.0,
        min_or_close=50.0,
        max_positions=10,
        position_size_usd=10_000.0,
        initial_stop_type="midpoint",
        trail_trigger_r=1.0,
        trail_distance_r=0.5,
        exit_minute_idx=389,
        exit_reason_time="close",
    ),
    "L3-V2": StrategyConfig(
        strategy_id="L3-V2",
        desk_key="orb5atrmid",
        name="5-min ATR ORB, variation 2",
        or_minutes=5,
        min_relvol=1.0,
        min_adv20=5_000_000.0,
        min_atr14=5.00,
        min_atr14_inclusive=True,
        min_prev_close=50.0,
        min_day_open=5.0,
        min_or_close=50.0,
        max_positions=10,
        position_size_usd=10_000.0,
        initial_stop_type="midpoint",
        trail_trigger_r=1.0,
        trail_distance_r=0.5,
        exit_minute_idx=389,
        exit_reason_time="close",
    ),
}
