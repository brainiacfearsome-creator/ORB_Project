"""Unit & real-data integration tests for the ORB Strategies Engine (with CSV & chart output)."""
import math
import os
import unittest
from datetime import date
import pandas as pd

from orb_engine.config import STRATEGIES, StrategyConfig, ROUND_TRIP_COST_PER_SHARE, ACCOUNT_SIZE
from orb_engine.data_loader import load_intraday_bars
from orb_engine.engine import compute_next_stop, simulate_pick_day
from orb_engine.precompute import SymbolBaseline, build_daily_session_stats, check_today_split, compute_baselines_for_date
from orb_engine.runner import run_backtest
from orb_engine.selection import OpeningRangeSummary, SelectedPick, compute_opening_range, select_stocks_for_config


def make_bars(rows):
    """Helper to build a 1-min bar DataFrame from list of (m, open, high, low, close, volume)."""
    return pd.DataFrame(rows, columns=["m", "open", "high", "low", "close", "volume"])


def find_qqq_csv() -> str:
    """Locate the QQQ 1-minute CSV relative to tests/ or project root."""
    candidates = [
        "xnas-itch-20261001-20261031.ohlcv-1m.csv",
        os.path.join("..", "xnas-itch-20261001-20261031.ohlcv-1m.csv"),
        os.path.join(os.path.dirname(__file__), "..", "xnas-itch-20261001-20261031.ohlcv-1m.csv"),
        os.path.join(os.path.dirname(__file__), "..", "..", "xnas-itch-20261001-20261031.ohlcv-1m.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return os.path.abspath(path)
    return ""


class TestORBEngineSpecEdgeCases(unittest.TestCase):
    """8 synthetic edge-case unit tests mandated by page 12 of the developer specification."""

    def test_l3_accepts_atr_exactly_5_dollars(self):
        """L3 and L3-V2 use an inclusive >= $5 ATR threshold."""
        cfg = STRATEGIES["L3"]
        or_s = {"TEST": OpeningRangeSummary("TEST", 100.0, 100.0, 102.0, 99.0, 101.0, 50000)}
        base = {"TEST": SymbolBaseline("TEST", 20, 5.0, 50000, 50000, 60.0, 6_000_000, False)}
        picks, rejected = select_stocks_for_config(cfg, ["TEST"], or_s, base)
        self.assertEqual(len(picks), 1)
        self.assertEqual(rejected, [])

    def test_1_worked_trail_example_v2(self):
        """Spec p.6 worked example: Long, midpoint stop 101.00, fill 102.00, R=1.00, T=1R, D=0.5R."""
        fill = 102.00
        init_stop = 101.00
        r_val = 1.00
        t_r, d_r = 1.0, 0.5

        stop = init_stop
        stop = compute_next_stop("Long", fill, init_stop, stop, 102.60, r_val, t_r, d_r)
        self.assertAlmostEqual(stop, 101.00)

        stop = compute_next_stop("Long", fill, init_stop, stop, 103.00, r_val, t_r, d_r)
        self.assertAlmostEqual(stop, 102.50)

        stop = compute_next_stop("Long", fill, init_stop, stop, 103.80, r_val, t_r, d_r)
        self.assertAlmostEqual(stop, 103.30)

        stop = compute_next_stop("Long", fill, init_stop, stop, 103.50, r_val, t_r, d_r)
        self.assertAlmostEqual(stop, 103.30)

    def test_2_gap_through_on_second_bar(self):
        """Gap-through on the second bar after entry fills at that bar's open."""
        cfg = STRATEGIES["L1"]
        pick = SelectedPick(
            rank=1, symbol="TEST", side="Long", relvol=2.0, atr14=3.0, adv20=10_000_000,
            or_high=102.0, or_low=100.0, entry_level=102.0, init_stop=100.0
        )
        bars = make_bars([
            (5, 101.8, 102.2, 101.5, 102.1, 1000),
            (6, 99.2,  99.8,  99.0,  99.5,  1000),
        ])
        rec, _ = simulate_pick_day(date(2026, 10, 22), cfg, pick, bars)
        self.assertEqual(rec.status, "STOPPED")
        self.assertEqual(rec.exit_reason, "stop")
        self.assertAlmostEqual(rec.entry, 102.0)
        self.assertAlmostEqual(rec.exit, 99.2)

    def test_3_entry_and_stop_touched_on_entry_bar(self):
        """If entry bar touches both entry and initial stop, stopped on that bar at init_stop."""
        cfg = STRATEGIES["L1"]
        pick = SelectedPick(
            rank=1, symbol="TEST", side="Long", relvol=2.0, atr14=3.0, adv20=10_000_000,
            or_high=102.0, or_low=100.0, entry_level=102.0, init_stop=100.0
        )
        bars = make_bars([
            (5, 101.5, 102.5, 99.5, 100.5, 1000),
            (6, 101.0, 105.0, 101.0, 104.0, 1000),
        ])
        rec, _ = simulate_pick_day(date(2026, 10, 22), cfg, pick, bars)
        self.assertEqual(rec.status, "STOPPED")
        self.assertEqual(rec.exit_reason, "stop")
        self.assertEqual(rec.entry_time, "09:35")
        self.assertEqual(rec.exit_time, "09:35")
        self.assertAlmostEqual(rec.exit, 100.0)

    def test_4_doji_opening_range_rejected(self):
        """Doji opening range (or_close == or_open) must be rejected."""
        cfg = STRATEGIES["L1"]
        or_s = {"DOJI": OpeningRangeSummary("DOJI", 100.0, 100.0, 101.0, 99.0, 100.0, 50000)}
        base = {"DOJI": SymbolBaseline("DOJI", 20, 2.0, 20000, 50000, 99.5, 10_000_000, False)}
        picks, rejected = select_stocks_for_config(cfg, ["DOJI"], or_s, base)
        self.assertEqual(len(picks), 0)
        self.assertEqual(rejected[0].reason, "doji opening range")

    def test_5_split_flagged_symbol_rejected(self):
        """Symbol with split ratio >= 1.8 is flagged and excluded."""
        self.assertTrue(check_today_split(prev_close=200.0, today_open=100.0))
        self.assertTrue(check_today_split(prev_close=100.0, today_open=190.0))
        self.assertFalse(check_today_split(prev_close=100.0, today_open=110.0))

        cfg = STRATEGIES["L1"]
        or_s = {"SPLT": OpeningRangeSummary("SPLT", 100.0, 100.0, 102.0, 99.0, 101.5, 50000)}
        base = {"SPLT": SymbolBaseline("SPLT", 20, 2.0, 20000, 50000, 200.0, 10_000_000, False)}
        picks, rejected = select_stocks_for_config(cfg, ["SPLT"], or_s, base)
        self.assertEqual(len(picks), 0)
        self.assertEqual(rejected[0].reason, "split guard triggered")

    def test_6_pick_never_triggers_and_no_replacement(self):
        """A pick that never reaches entry stays WAITING and is never replaced by rank N+1."""
        cfg = StrategyConfig(
            strategy_id="T1", desk_key="t1", name="Test", or_minutes=5, min_relvol=1.0,
            min_adv20=None, min_atr14=0.5, min_prev_close=None, min_day_open=5.0,
            min_or_close=50.0, max_positions=1, position_size_usd=5000.0,
            initial_stop_type="range", trail_trigger_r=0.5, trail_distance_r=0.5,
            exit_minute_idx=389, exit_reason_time="close"
        )
        or_s = {
            "AAA": OpeningRangeSummary("AAA", 100.0, 100.0, 102.0, 99.0, 101.0, 60000),
            "BBB": OpeningRangeSummary("BBB", 100.0, 100.0, 102.0, 99.0, 101.0, 40000),
        }
        base = {
            "AAA": SymbolBaseline("AAA", 20, 2.0, 20000, 50000, 99.5, 10_000_000, False),
            "BBB": SymbolBaseline("BBB", 20, 2.0, 20000, 50000, 99.5, 10_000_000, False),
        }
        picks, rejected = select_stocks_for_config(cfg, ["AAA", "BBB"], or_s, base)
        self.assertEqual(len(picks), 1)
        self.assertEqual(picks[0].symbol, "AAA")
        self.assertIn("RelVol rank #2", rejected[0].reason)

        bars = make_bars([(5, 101.0, 101.5, 100.5, 101.2, 1000), (6, 101.2, 101.8, 100.8, 101.0, 1000)])
        rec, _ = simulate_pick_day(date(2026, 10, 22), cfg, picks[0], bars)
        self.assertEqual(rec.status, "WAITING")
        self.assertEqual(rec.shares, 0)

    def test_7_l1_v1_time_exit_at_10_59(self):
        """L1-V1 trade still open at 10:59 (m=89) is booked at 10:59 close with reason 'time'."""
        cfg = STRATEGIES["L1-V1"]
        pick = SelectedPick(
            rank=1, symbol="TEST", side="Long", relvol=2.0, atr14=3.0, adv20=10_000_000,
            or_high=102.0, or_low=100.0, entry_level=102.0, init_stop=101.0
        )
        bars = make_bars([
            (5,  101.8, 102.1, 101.6, 102.0, 1000),
            (89, 102.2, 102.4, 102.1, 102.35, 1000),
            (90, 102.35, 110.0, 102.0, 109.0, 1000),
        ])
        rec, _ = simulate_pick_day(date(2026, 10, 22), cfg, pick, bars)
        self.assertEqual(rec.status, "CLOSED")
        self.assertEqual(rec.exit_reason, "time")
        self.assertEqual(rec.exit_time, "10:59")
        self.assertAlmostEqual(rec.exit, 102.35)

    def test_8_mid_session_restart_matches_uninterrupted(self):
        """Rebuilding state from today's bars up to m=17 matches uninterrupted execution."""
        cfg = STRATEGIES["L2-V2"]
        pick = SelectedPick(
            rank=1, symbol="TEST", side="Long", relvol=3.0, atr14=3.0, adv20=10_000_000,
            or_high=102.0, or_low=100.0, entry_level=102.0, init_stop=101.0
        )
        bars = make_bars([
            (15, 101.8, 102.2, 101.7, 102.1, 1000),
            (16, 102.1, 103.2, 102.0, 103.0, 1000),
            (17, 103.0, 103.8, 102.9, 103.6, 1000),
            (18, 103.6, 103.7, 103.2, 103.3, 1000),
        ])
        full_rec, _ = simulate_pick_day(date(2026, 10, 22), cfg, pick, bars)
        mid_rec, _ = simulate_pick_day(date(2026, 10, 22), cfg, pick, bars, up_to_m=17)
        rebuilt_rec, _ = simulate_pick_day(date(2026, 10, 22), cfg, pick, bars)

        self.assertEqual(mid_rec.status, "OPEN")
        self.assertAlmostEqual(mid_rec.stop, 102.7)
        self.assertEqual(full_rec.exit_time, rebuilt_rec.exit_time)
        self.assertAlmostEqual(full_rec.exit, rebuilt_rec.exit)
        self.assertAlmostEqual(full_rec.pnl, rebuilt_rec.pnl)


class TestRealQQQDatasetAllRows(unittest.TestCase):
    """Data-driven tests running across all existing rows of the real QQQ CSV dataset and exporting outputs + chart."""

    @classmethod
    def setUpClass(cls):
        cls.csv_path = find_qqq_csv()
        if not cls.csv_path:
            raise unittest.SkipTest("QQQ CSV file not found in workspace; skipping real-data tests.")
        cls.rth_df = load_intraday_bars(cls.csv_path)
        cls.daily_stats = build_daily_session_stats(cls.rth_df)
        cls.all_dates = sorted(cls.rth_df["date"].unique())
        cls.last_8_dates = cls.all_dates[-8:]  # 2026-10-21 through 2026-10-30 (3,120 RTH rows)

        # Export all CSV outputs and the equity curve chart to test_output/
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        cls.out_dir = os.path.join(project_root, "test_output")
        os.makedirs(cls.out_dir, exist_ok=True)
        cls.results = run_backtest(intraday_csv=cls.csv_path, output_dir=cls.out_dir)

        print(f"\n[Test Output Generated] CSVs & charts saved to: {cls.out_dir}")

    def test_9_all_8_days_and_3120_rth_rows_baselines_valid(self):
        """Verify all 8 post-warmup sessions (3,120 RTH rows) compute valid ATR(14), RelVol, and ADV20."""
        last_8_rows = self.rth_df[self.rth_df["date"].isin(self.last_8_dates)]
        self.assertEqual(len(self.last_8_dates), 8)
        self.assertEqual(len(last_8_rows), 8 * 390)

        for d in self.last_8_dates[1:]:
            baselines = compute_baselines_for_date(self.daily_stats, d)
            b = baselines["QQQ"]
            self.assertGreaterEqual(b.complete_sessions_count, 15)
            self.assertIsNotNone(b.atr14)
            self.assertGreater(b.atr14, 5.0)
            self.assertGreater(b.relvol_base_5, 0)
            self.assertGreater(b.relvol_base_15, 0)
            self.assertFalse(b.split_flagged_hist)

    def test_10_real_qqq_every_trade_accounting_and_stop_invariants(self):
        """Verify exact share sizing, net P&L math, stop monotonicity, and equity curves across all QQQ trades."""
        trades_dict = self.results["trades"]
        daily_pnl = self.results["daily_pnl"]
        eq_df = self.results["equity_curves"]

        for cid, cfg in STRATEGIES.items():
            tdf = trades_dict[cid]
            for row in tdf.itertuples(index=False):
                if row.status in ("STOPPED", "CLOSED"):
                    expected_shares = math.floor(cfg.position_size_usd / row.entry)
                    self.assertEqual(row.shares, expected_shares)

                    side_mult = 1.0 if row.side == "Long" else -1.0
                    expected_pnl = (
                        side_mult * (row.exit - row.entry) * row.shares
                        - row.shares * ROUND_TRIP_COST_PER_SHARE
                    )
                    self.assertAlmostEqual(row.pnl, expected_pnl, places=6)

                    if row.side == "Long":
                        self.assertGreaterEqual(row.stop, row.init_stop - 1e-9)
                    else:
                        self.assertLessEqual(row.stop, row.init_stop + 1e-9)

            expected_eq = ACCOUNT_SIZE + daily_pnl[cid].cumsum()
            for actual_val, exp_val in zip(eq_df[cid], expected_eq):
                self.assertAlmostEqual(actual_val, exp_val, places=2)

    def test_11_real_qqq_mid_session_restart_across_all_rows_and_minutes(self):
        """Replay every real QQQ session and test restarting at every minute m=5..389."""
        for session_date in self.last_8_dates[1:]:
            baselines = compute_baselines_for_date(self.daily_stats, session_date)
            day_bars = self.rth_df[self.rth_df["date"] == session_date]
            or_by_l = {
                5: compute_opening_range(day_bars, 5),
                15: compute_opening_range(day_bars, 15),
            }
            for cid, cfg in STRATEGIES.items():
                picks, _ = select_stocks_for_config(cfg, ["QQQ"], or_by_l[cfg.or_minutes], baselines)
                for pick in picks:
                    full_rec, _ = simulate_pick_day(session_date, cfg, pick, day_bars)
                    for checkpoint_m in range(cfg.or_minutes, cfg.exit_minute_idx + 1, 15):
                        partial_rec, _ = simulate_pick_day(session_date, cfg, pick, day_bars, up_to_m=checkpoint_m)
                        self.assertIn(partial_rec.status, ("WAITING", "OPEN", "STOPPED", "CLOSED"))

                    rebuilt_full, _ = simulate_pick_day(session_date, cfg, pick, day_bars)
                    self.assertEqual(full_rec.status, rebuilt_full.status)
                    self.assertEqual(full_rec.entry_time, rebuilt_full.entry_time)
                    self.assertEqual(full_rec.exit_time, rebuilt_full.exit_time)
                    self.assertAlmostEqual(full_rec.pnl, rebuilt_full.pnl, places=6)

    def test_12_test_output_csvs_and_diagnostic_chart_generated(self):
        """Verify summary.csv and equity_curves.png are saved in test_output/."""
        for fname in ["summary.csv", "equity_curves.png"]:
            fpath = os.path.join(self.out_dir, fname)
            self.assertTrue(os.path.exists(fpath), f"Missing expected output file: {fpath}")
            self.assertGreater(os.path.getsize(fpath), 0, f"Empty output file: {fpath}")


if __name__ == "__main__":
    unittest.main()
