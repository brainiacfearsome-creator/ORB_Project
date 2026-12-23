# Opening Range Breakout (ORB) Engine

Parameter-driven Python backtesting and signal engine running **six intraday ORB configurations** (`L1`, `L2`, `L3`, `L1-V1`, `L2-V2`, `L3-V2`) simultaneously in isolated **\$100,000 cash accounts** with fixed dollar sizing and **\$0.027/share** round-trip costs.

---

## 1. Strategy Configurations

| ID | Desk Key | OR ($L$) | Selection Filters | Top $N$ / Size | Initial Stop | Trailing Stop ($T$ / $D$) | Exit |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **L1** | `orb5` | 5m | $\text{RelVol} \ge 1.0$, $\text{ATR} > \$0.50$ | 20 / \$5k | Range | From $+0.5R$, trail $0.5R$ | 15:59 |
| **L2** | `orb15` | 15m | $\text{RelVol} \ge 2.5$, $\text{ADV20} \ge 5\text{M}$, $\text{ATR} > \$0.50$ | 10 / \$10k | Range | From $+0.5R$, trail $0.5R$ | 15:59 |
| **L3** | `orb5atr` | 5m | $\text{RelVol} \ge 1.0$, $\text{ADV20} \ge 5\text{M}$, $\text{PrevClose} > \$50$, $\text{ATR} \ge \$5.00$ | 10 / \$10k | Range | From $+2.0R$, trail $1.0R$ | 15:59 |
| **L1-V1** | `orb5mid` | 5m | Same as **L1** | 20 / \$5k | Midpoint | From $+0.5R$, trail $0.5R$ | 11:00 |
| **L2-V2** | `orb15mid` | 15m | Same as **L2** | 10 / \$10k | Midpoint | From $+1.0R$, trail $0.5R$ | 15:59 |
| **L3-V2** | `orb5atrmid` | 5m | Same as **L3** | 10 / \$10k | Midpoint | From $+1.0R$, trail $0.5R$ | 15:59 |

*Base rules:* $\text{Day Open} > \$5$, $\text{OR Close} > \$50$, non-doji OR, split guard clear ($\text{jump} < 1.8$), and $\ge 15$ complete prior sessions ($\ge 200$ bars/day).

---

## 2. Project Structure

```text
├── main.py                  # CLI entry point
├── requirements.txt         # Dependencies (pandas, matplotlib)
├── orb_engine/
│   ├── config.py            # Strategy parameters & shared constants
│   ├── data_loader.py       # RTH filtering (09:30–15:59 ET) & minute indexing (m = 0..389)
│   ├── precompute.py        # Pre-09:30 ATR(14), RelVol baselines, ADV20 & split guard
│   ├── selection.py         # End-of-range filtering, RelVol ranking & rejection logs
│   ├── engine.py            # Stop entries, closed-bar trailing stops & time/EOD exits
│   ├── runner.py            # Multi-strategy session orchestrator
│   └── reporting.py         # Summary metrics (Sharpe, Max DD, Win Rate) & equity chart
├── tests/
│   └── test_orb_engine.py   # 8 specification acceptance unit tests
└── output/                  # Backtest logs, summary.csv & equity_curves.png
```

---

## 3. Quick Start

Run commands from either the project root or this repository's parent folder. Input and
output paths are resolved against the current directory first, then the `orb_project`
project root.

```bash
# 1. Setup environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Run unit tests (8 acceptance cases)
python -m unittest discover -s tests -v

# 3. Run backtest on single-symbol sample (e.g., QQQ)
python main.py --data xnas-itch-20261001-20261031.ohlcv-1m.csv --output test_output

# 4. Run on full 850-symbol consolidated dataset
python main.py --data equs_mini_1m.csv --universe universe_850.csv --adv20 adv20.csv --strict-adv --output output
```

---

## 4. Outputs (`output/`)

* `summary.csv` & `equity_curves.png` — Performance metrics and account equity curves across all 6 configs.
* `trades_<desk_key>.csv` & `rejected_<desk_key>.csv` — Per-strategy trade logs and daily rejection audit reasons.
* `daily_pnl.csv`, `equity_curves.csv` & `event_feed.csv` — Daily P&L series and chronological `ENTRY`/`EXIT` events.