"""CLI entry point for running the ORB Strategies Engine."""
import argparse
import os
from orb_engine.runner import run_backtest
from orb_engine.data_loader import resolve_output_dir
from orb_engine.reporting import (
    compute_summary_table,
    plot_equity_curves,
    print_performance_indicators,
)


def main():
    parser = argparse.ArgumentParser(description="Run ORB Strategies Engine (3 Live + 2 Stop Variations)")
    parser.add_argument("--data", required=True, help="Path to 1-minute OHLCV CSV (Databento format)")
    parser.add_argument("--universe", default=None, help="Optional path to universe_850.csv")
    parser.add_argument("--adv20", default=None, help="Optional path to consolidated ADV20 CSV")
    parser.add_argument("--output", default="test_output", help="Output directory for logs and charts")
    parser.add_argument(
        "--allow-mini-adv-fallback",
        action="store_true",
        help="DEPRECATED/diagnostic only: allow MINI volume as fallback when --adv20 is not provided",
    )
    args = parser.parse_args()

    resolved_output = resolve_output_dir(args.output)

    res = run_backtest(
        intraday_csv=args.data,
        output_dir=resolved_output,
        universe_csv=args.universe,
        adv20_csv=args.adv20,
        fallback_adv_from_bars=args.allow_mini_adv_fallback,
    )

    summary = compute_summary_table(res["trades"], res["daily_pnl"])
    summary.to_csv(os.path.join(resolved_output, "summary.csv"), index=False)
    plot_equity_curves(res["equity_curves"], os.path.join(resolved_output, "equity_curves.png"))

    print("\n=== ORB Strategies Summary ===")
    print(summary.to_string(index=False))
    print_performance_indicators(summary)
    print(f"\nOutputs saved to: {resolved_output}")


if __name__ == "__main__":
    main()
