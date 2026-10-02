"""MT5 실시간 관찰 루프.

M5 봉이 닫힐 때마다 M5/M15/H1/H4 를 다시 읽어
  1) H4·H1 추세를 판단하고
  2) M15·M5 가격 움직임으로 reaction 을 선택해 출력한다.
주문은 내지 않는다 (--position 으로 현재 보유 상태만 전달).

예) python scripts/observe_mt5.py EURUSD
"""
import argparse
import time
from datetime import datetime, timezone

from rect_rl import MTFPipeline, Trend
from rect_rl.data import MT5Source


def fmt_trend(t: Trend) -> str:
    return {Trend.UP: "▲UP", Trend.DOWN: "▼DOWN", Trend.RANGE: "■RANGE"}[t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol")
    ap.add_argument("--position", type=int, default=0, choices=[-1, 0, 1])
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--login", type=int)
    ap.add_argument("--password")
    ap.add_argument("--server")
    args = ap.parse_args()

    src = MT5Source(args.symbol, args.login, args.password, args.server)
    pipe = MTFPipeline()
    last_bar = None
    try:
        while True:
            frames = src.fetch_all()
            bar_time = frames["M5"].index[-1]
            if bar_time != last_bar:
                last_bar = bar_time
                table = pipe.build(frames)
                t, row = table.index[-1], table.iloc[-1]
                bias, dec = pipe.decide(row, args.position)
                print(f"[{t}] {args.symbol}  H4 {fmt_trend(Trend(pipe._trend(row, 'H4')))} "
                      f"H1 {fmt_trend(Trend(pipe._trend(row, 'H1')))}  bias={bias.phase}({bias.strength:.2f})"
                      f"  → {dec.reaction.name}  {dec.reason}"
                      + (f"  conf={dec.confidence:.2f} SL={dec.stop:.5f} TP={dec.target:.5f}" if dec.stop else ""))
            if args.once:
                break
            now = datetime.now(timezone.utc)
            time.sleep(max(5, 300 - (now.minute % 5) * 60 - now.second + 2))
    finally:
        src.shutdown()


if __name__ == "__main__":
    main()
