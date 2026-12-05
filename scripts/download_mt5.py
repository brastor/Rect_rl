"""로컬 MT5 터미널(FP Markets 등)에서 M5/M15/H1/H4 봉 데이터를 받아 data/ 에 CSV 로 저장한다.

준비 (Windows):
  1) MT5 터미널을 실행하고 로그인해 둔다.
  2) 도구 > 옵션 > 차트 > '차트의 최대 바 수' 를 Unlimited 로 (긴 기간을 받으려면).
  3) pip install -e .[mt5]

예)
  python scripts/download_mt5.py EURUSD --years 2
  python scripts/download_mt5.py EURUSD XAUUSD --from 2023-01-01 --push
  python scripts/download_mt5.py --list EUR        # 브로커 심볼 이름 확인 (접미사 .r 등)
"""
import argparse
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

TFS = ("M5", "M15", "H1", "H4")
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--years", type=float, default=2.0, help="--from 이 없을 때 오늘부터 거슬러 올라갈 기간")
    ap.add_argument("--from", dest="date_from", help="YYYY-MM-DD")
    ap.add_argument("--to", dest="date_to", help="YYYY-MM-DD (기본: 지금)")
    ap.add_argument("--tfs", nargs="+", default=list(TFS), choices=TFS)
    ap.add_argument("--list", metavar="PATTERN", help="패턴이 포함된 심볼 목록만 출력")
    ap.add_argument("--path", help="terminal64.exe 경로 (터미널이 여러 개일 때)")
    ap.add_argument("--push", action="store_true", help="저장 후 git add/commit/push")
    args = ap.parse_args()

    import MetaTrader5 as mt5

    if not (mt5.initialize(path=args.path) if args.path else mt5.initialize()):
        raise SystemExit(f"MT5 initialize 실패: {mt5.last_error()}  — 터미널이 실행·로그인되어 있는지 확인하세요.")
    try:
        acc = mt5.account_info()
        print(f"연결됨: {mt5.terminal_info().company} / 계정 {acc.login if acc else '?'} / 서버 {acc.server if acc else '?'}")

        if args.list is not None:
            for s in mt5.symbols_get(f"*{args.list}*") or []:
                print(s.name)
            return
        if not args.symbols:
            raise SystemExit("심볼을 지정하세요. 이름을 모르면 --list EUR 처럼 먼저 확인하세요.")

        date_to = pd.Timestamp(args.date_to).to_pydatetime() if args.date_to else datetime.now() + timedelta(days=1)
        date_from = (pd.Timestamp(args.date_from).to_pydatetime() if args.date_from
                     else date_to - timedelta(days=365 * args.years))
        DATA_DIR.mkdir(exist_ok=True)
        saved = []
        for sym in args.symbols:
            if not mt5.symbol_select(sym, True):
                cands = [s.name for s in mt5.symbols_get(f"*{sym}*") or []][:10]
                print(f"[건너뜀] {sym}: 심볼 없음. 후보: {cands}")
                continue
            for tf in args.tfs:
                rates = mt5.copy_rates_range(sym, getattr(mt5, f"TIMEFRAME_{tf}"), date_from, date_to)
                if rates is None or len(rates) == 0:
                    print(f"[실패] {sym} {tf}: {mt5.last_error()}")
                    continue
                df = pd.DataFrame(rates)
                # 아직 형성 중인 마지막 봉은 제외 (봉 시작 + 기간 > 서버 현재 시각)
                tick = mt5.symbol_info_tick(sym)
                if tick is not None:
                    secs = {"M5": 300, "M15": 900, "H1": 3600, "H4": 14400}[tf]
                    df = df[df["time"] + secs <= tick.time]
                df["time"] = pd.to_datetime(df["time"], unit="s")  # 브로커 서버 시각
                df = df.rename(columns={"tick_volume": "volume"})[["time", "open", "high", "low", "close", "volume", "spread"]]
                path = DATA_DIR / f"{sym}_{tf}.csv"
                df.to_csv(path, index=False)
                saved.append(path)
                print(f"[저장] {path.name}: {len(df):,} 봉  {df.time.iloc[0]} ~ {df.time.iloc[-1]}")
    finally:
        mt5.shutdown()

    if args.push and saved:
        repo = DATA_DIR.parent
        subprocess.run(["git", "add", *map(str, saved)], cwd=repo, check=True)
        msg = f"Add MT5 data: {', '.join(args.symbols)} {' '.join(args.tfs)}"
        subprocess.run(["git", "commit", "-m", msg], cwd=repo, check=True)
        # 원격이 앞서 있으면 push 가 거부되므로 먼저 rebase 로 받아온다
        subprocess.run(["git", "pull", "--rebase"], cwd=repo, check=True)
        r = subprocess.run(["git", "push"], cwd=repo)
        if r.returncode != 0:
            raise SystemExit("push 실패 — 위 git 메시지를 확인하세요. 파일은 data/ 에 저장되어 있습니다.")
        print("push 완료:", subprocess.run(["git", "log", "--oneline", "-1"], cwd=repo,
                                          capture_output=True, text=True).stdout.strip())


if __name__ == "__main__":
    main()
