"""Data loading and regular-session (09:30-15:59 ET) preprocessing."""
from typing import Dict, Optional, Set
from pathlib import Path
import pandas as pd


def resolve_project_path(path: str) -> Path:
    """Resolve a file or directory relative to the CWD or project root."""
    project_root = Path(__file__).resolve().parent.parent
    supplied = Path(path).expanduser()

    candidates = []
    if supplied.is_absolute():
        candidates.append(supplied)
    else:
        candidates.extend([
            Path.cwd() / supplied,
            project_root / supplied,
            project_root / supplied.name,
            project_root / "data" / supplied.name,
            project_root.parent / supplied.name,
        ])

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    searched = "\n".join(f"  - {candidate.resolve()}" for candidate in candidates)
    raise FileNotFoundError(f"Path not found: {path}\nSearched:\n{searched}")


def resolve_input_csv(path: str) -> str:
    """Return a resolved CSV path or raise a clear folder-location error."""
    resolved = resolve_project_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Expected a file, but found: {resolved}")
    return str(resolved)


def resolve_output_dir(path: str) -> str:
    """Resolve an output directory relative to CWD or project root."""
    project_root = Path(__file__).resolve().parent.parent
    supplied = Path(path).expanduser()
    if supplied.is_absolute():
        resolved = supplied
    elif (Path.cwd() / supplied).exists():
        resolved = Path.cwd() / supplied
    else:
        resolved = project_root / supplied
    resolved.mkdir(parents=True, exist_ok=True)
    return str(resolved.resolve())


def load_intraday_bars(
    csv_path: str,
    universe_csv: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load 1-minute OHLCV bars from Databento-style CSV.
    Filters to regular trading hours (09:30:00 - 15:59:59 America/New_York)
    and adds `date` (datetime.date) and `m` (minute index 0..389).
    """
    resolved_csv_path = resolve_input_csv(csv_path)
    df = pd.read_csv(resolved_csv_path)
    required = {"ts_event", "open", "high", "low", "close", "volume", "symbol"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    if universe_csv is not None:
        resolved_universe_path = resolve_input_csv(universe_csv)
        uni_df = pd.read_csv(resolved_universe_path)
        col = "Symbol" if "Symbol" in uni_df.columns else uni_df.columns[0]
        allowed: Set[str] = set(uni_df[col].astype(str).str.strip().unique())
        df = df[df["symbol"].isin(allowed)].copy()

    ts_utc = pd.to_datetime(df["ts_event"], utc=True)
    ts_et = ts_utc.dt.tz_convert("America/New_York")
    df["ts_et"] = ts_et
    df["date"] = ts_et.dt.date
    minute_of_day = ts_et.dt.hour * 60 + ts_et.dt.minute
    df["m"] = minute_of_day - (9 * 60 + 30)

    # Regular session only: 09:30 (m=0) through 15:59 (m=389)
    rth = df[(df["m"] >= 0) & (df["m"] <= 389)].copy()
    rth = rth.sort_values(["symbol", "date", "m"]).reset_index(drop=True)
    return rth


def load_adv20_csv(adv_csv_path: str) -> Dict[tuple, float]:
    """
    Load optional consolidated daily ADV20 lookup.
    Expected columns: date, symbol, adv20
    Returns dict[(date, symbol)] -> adv20
    """
    resolved_adv_path = resolve_input_csv(adv_csv_path)
    adv_df = pd.read_csv(resolved_adv_path)
    adv_df["date"] = pd.to_datetime(adv_df["date"]).dt.date
    return {
        (row["date"], row["symbol"]): float(row["adv20"])
        for _, row in adv_df.iterrows()
    }
