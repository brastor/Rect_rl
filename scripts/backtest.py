"""규칙 기반 MTF 파이프라인 / RL 환경 베이스라인 점검.

예) python scripts/backtest.py                 # 합성 데이터
    python scripts/backtest.py --csv EURUSD_M5.csv
"""
import argparse

import numpy as np

from rect_rl import MTFPipeline
from rect_rl.data import frames_from_m5, load_csv, synthetic_m5
from rect_rl.env import EnvConfig, ReactionEnv, rollout
from rect_rl.types import Reaction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="M5 OHLCV CSV (MT5 내보내기 형식 지원)")
    ap.add_argument("--bars", type=int, default=20_000)
    ap.add_argument("--out", help="의사결정 로그 CSV 저장 경로")
    args = ap.parse_args()

    m5 = load_csv(args.csv) if args.csv else synthetic_m5(args.bars)
    frames = frames_from_m5(m5)

    log = MTFPipeline().run(frames)
    print("== reaction 분포 ==\n", log.reaction.value_counts().to_string())
    print("== H4/H1 국면 분포 ==\n", log.phase.value_counts(normalize=True).round(3).to_string())
    print("== 진입 사례 ==\n", log[log.reaction.isin(["BUY", "SELL"])].head(10)[["phase", "reaction", "reason", "confidence"]].to_string())
    if args.out:
        log.to_csv(args.out)

    env = ReactionEnv(frames, EnvConfig(episode_len=None))
    policies = {
        "wait": lambda e, o: Reaction.WAIT,
        "random": lambda e, o: np.random.randint(len(Reaction)),
        "rule (H4/H1→M15/M5)": lambda e, o: e.rule_action(),
        "oracle (상한)": lambda e, o: e.oracle_action(),
    }
    print("== RL 환경 rollout (전체 구간) ==")
    for name, pol in policies.items():
        r = rollout(env, pol)
        print(f"{name:22s} reward={r['reward']:9.1f}  pnl(ATR)={r['pnl_atr']:8.1f}  trades={r['trades']}")


if __name__ == "__main__":
    main()
