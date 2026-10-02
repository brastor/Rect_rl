"""data/{SYMBOL}_*.csv 로 거래 단위 백테스트.

예) python scripts/run_real_backtest.py EURUSD --out data/../reports
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from rect_rl import MTFPipeline
from rect_rl.backtest import BacktestConfig, breakdown, run_backtest, summarize
from rect_rl.data import load_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--pip", type=float, default=0.0001)
    ap.add_argument("--out", help="거래 내역 저장 폴더")
    args = ap.parse_args()

    t0 = time.time()
    frames = load_frames(args.symbol, args.data_dir)
    pipe = MTFPipeline()
    table = pipe.build(frames)
    cfg = BacktestConfig(pip=args.pip)
    trades = run_backtest(frames, pipe, cfg, table)
    flipped = run_backtest(frames, pipe, BacktestConfig(pip=args.pip, flip_direction=True), table)
    m5 = frames["M5"]
    print(f"{args.symbol}  {m5.index[0]} ~ {m5.index[-1]}  ({len(m5):,} M5 봉, {time.time() - t0:.0f}s)")
    print("\n== 전체 ==")
    print(pd.DataFrame({"strategy": summarize(trades), "direction_flipped": summarize(flipped)}).to_string())
    if trades.empty:
        return
    trades["side_name"] = trades["side"].map({1: "long", -1: "short"})
    trades["quarter"] = trades["entry_time"].dt.to_period("Q").astype(str)
    for col in ("phase", "setup", "side_name", "exit_reason", "quarter"):
        print(f"\n== {col} 별 ==")
        print(breakdown(trades, col).to_string())
    print(f"\n평균 스프레드 {trades.spread_pips.mean():.2f} pip, 평균 손절폭 {trades.risk_pips.mean():.1f} pip")
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        trades.to_csv(Path(args.out) / f"{args.symbol}_trades.csv", index=False)


if __name__ == "__main__":
    main()
