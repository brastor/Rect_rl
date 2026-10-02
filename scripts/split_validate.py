"""IS / OOS 분할 검증.

1) IS 구간에서만 파라미터 그리드를 평가해 하나를 선택 (기준: 거래 수 하한을 만족하는 조합 중 IS profit factor 최대)
2) 선택된 조합과 기존 기본값을 OOS 구간에서 '한 번만' 평가

예) python scripts/split_validate.py EURUSD --split 2026-01-01
"""
import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from rect_rl import MTFPipeline, ReactionSelector
from rect_rl.backtest import BacktestConfig, run_backtest, summarize
from rect_rl.data import load_frames
from rect_rl.reaction import ReactionConfig

GRID = {
    "min_stop_atr": [1.0, 1.5, 2.0],
    "structure_exit": [True, False],
    "allowed_phases": [("aligned", "pullback", "emerging"), ("aligned", "pullback"), ("aligned",)],
    "reward_risk": [1.5, 2.0],
}
BASELINE = {"min_stop_atr": 1.0, "structure_exit": True,
            "allowed_phases": ("aligned", "pullback", "emerging"), "reward_risk": 2.0}

_G = {}


def evaluate(params, start=None, end=None):
    pipe = MTFPipeline(selector=ReactionSelector(ReactionConfig(**params)))
    tr = run_backtest(_G["frames"], pipe, BacktestConfig(start=start, end=end), _G["table"])
    return params, summarize(tr), tr


def _is_job(params):
    p, s, _ = evaluate(params, end=_G["split"])
    return p, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol")
    ap.add_argument("--split", default="2026-01-01")
    ap.add_argument("--min-trades", type=int, default=150)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    frames = load_frames(args.symbol)
    _G.update(frames=frames, table=MTFPipeline().build(frames), split=args.split)  # 피처는 파라미터와 무관

    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    with Pool() as pool:
        is_results = pool.map(_is_job, combos)

    rows = [{**{k: (",".join(v) if isinstance(v, tuple) else v) for k, v in p.items()}, **s} for p, s in is_results]
    is_df = pd.DataFrame(rows).sort_values("profit_factor", ascending=False)
    eligible = [(p, s) for p, s in is_results if s.get("trades", 0) >= args.min_trades]
    best_p, best_s = max(eligible, key=lambda x: (x[1]["profit_factor"], x[1]["total_pips"]))

    print(f"== IS (~{args.split}) 그리드 상위 10 / {len(combos)} ==")
    print(is_df.head(10).to_string(index=False))
    print("\n선택된 조합:", best_p)

    base_is = evaluate(BASELINE, end=args.split)[1]
    _, best_oos, best_tr = evaluate(best_p, start=args.split)
    _, base_oos, _ = evaluate(BASELINE, start=args.split)
    summary = pd.DataFrame({"baseline IS": base_is, "selected IS": best_s,
                            "baseline OOS": base_oos, "selected OOS": best_oos})
    print(f"\n== IS vs OOS ({args.split}~) ==")
    print(summary.to_string())

    if not best_tr.empty:
        best_tr["month"] = best_tr["entry_time"].dt.to_period("M").astype(str)
        print("\n== 선택 조합 OOS 월별 ==")
        print(best_tr.groupby("month")["pips"].agg(["count", "sum"]).round(1).to_string())

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    is_df.to_csv(out / f"{args.symbol}_is_grid.csv", index=False)
    (out / f"{args.symbol}_split_result.json").write_text(json.dumps(
        {"split": args.split, "selected": {k: list(v) if isinstance(v, tuple) else v for k, v in best_p.items()},
         "summary": summary.to_dict()}, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
