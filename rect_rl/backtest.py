"""거래 단위 백테스트 (pip 기준, 스프레드 반영).

- 신호: M5 봉 종가 시점의 MTFPipeline 결정
- 진입: 신호 봉 종가 (매수는 ask = bid + spread)
- 청산: 이후 M5 봉의 고가/저가로 손절·목표가 판정 (같은 봉에서 둘 다 닿으면 손절로 가정)
        또는 파이프라인의 EXIT 신호 → 해당 봉 종가
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .mtf import TIMEFRAMES
from .pipeline import MTFPipeline
from .types import Reaction


@dataclass
class BacktestConfig:
    pip: float = 0.0001
    point: float = 0.00001          # MT5 spread 컬럼 단위
    default_spread_pips: float = 1.0
    flip_direction: bool = False    # 진입 방향을 뒤집어 '추세 필터가 엣지가 있는가' 대조 실험
    start: str | None = None        # 이 시각 이후 신호만 진입 (지표는 전체 이력으로 계산)
    end: str | None = None          # 이 시각 이전 신호만 진입


def run_backtest(frames: dict[str, pd.DataFrame], pipeline: MTFPipeline | None = None,
                 config: BacktestConfig | None = None, table: pd.DataFrame | None = None) -> pd.DataFrame:
    cfg = config or BacktestConfig()
    pipe = pipeline or MTFPipeline()
    if table is None:
        table = pipe.build(frames)
    m5 = frames["M5"]
    hi = m5["high"].to_numpy()
    lo = m5["low"].to_numpy()
    if "spread" in m5.columns:
        spread = m5["spread"].to_numpy() * cfg.point
    else:
        spread = np.full(len(m5), cfg.default_spread_pips * cfg.pip)
    # table 은 M5 종가 시각 인덱스, m5 는 시가 시각 → 같은 순서
    assert len(table) == len(m5) and (table.index - TIMEFRAMES["M5"] == m5.index).all()

    start = pd.Timestamp(cfg.start) if cfg.start else None
    end = pd.Timestamp(cfg.end) if cfg.end else None
    trades, pos = [], None
    for i, (t, row) in enumerate(table.iterrows()):
        close = row["M5_close"]
        if pos is not None:
            side = pos["side"]
            # 1) 봉 내부 손절/목표 (진입 봉 다음부터)
            hit_stop = (lo[i] <= pos["stop"]) if side > 0 else (hi[i] + spread[i] >= pos["stop"])
            hit_tgt = (hi[i] >= pos["target"]) if side > 0 else (lo[i] + spread[i] <= pos["target"])
            exit_px = reason = None
            if hit_stop:
                exit_px, reason = pos["stop"], "stop"
            elif hit_tgt:
                exit_px, reason = pos["target"], "target"
            else:
                # 청산 규칙은 원래 신호 방향 기준으로 판단 (flip 대조 실험에서도 동일한 보유 기간)
                bias, dec = pipe.decide(row, pos["signal_side"])
                if dec.reaction == Reaction.EXIT:
                    exit_px = close + (spread[i] if side < 0 else 0.0)
                    reason = dec.reason
            if exit_px is not None:
                pips = (exit_px - pos["entry"]) * side / cfg.pip
                trades.append({**pos, "exit_time": t, "exit": exit_px, "exit_reason": reason,
                               "pips": pips, "bars": i - pos["i"]})
                pos = None
            continue

        if (start is not None and t < start) or (end is not None and t >= end):
            continue
        bias, dec = pipe.decide(row, 0)
        if dec.reaction not in (Reaction.BUY, Reaction.SELL):
            continue
        side = dec.reaction.direction
        stop_dist = abs(close - dec.stop)
        tgt_dist = abs(dec.target - close)
        signal_side = side
        if cfg.flip_direction:
            side = -side
        entry = close + (spread[i] if side > 0 else 0.0)
        ref = entry if side > 0 else close
        pos = {"entry_time": t, "i": i, "side": side, "signal_side": signal_side, "entry": entry,
               "stop": ref - side * stop_dist, "target": ref + side * tgt_dist,
               "risk_pips": stop_dist / cfg.pip, "phase": bias.phase,
               "setup": dec.details.get("setup"), "confidence": dec.confidence,
               "spread_pips": spread[i] / cfg.pip}
    out = pd.DataFrame(trades)
    if not out.empty:
        out["R"] = out["pips"] / out["risk_pips"]
    return out


def summarize(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0}
    p = trades["pips"]
    eq = p.cumsum()
    wins, losses = p[p > 0].sum(), -p[p < 0].sum()
    return {
        "trades": len(p),
        "win_rate": round(float((p > 0).mean()), 3),
        "total_pips": round(float(p.sum()), 1),
        "avg_pips": round(float(p.mean()), 2),
        "avg_R": round(float(trades["R"].mean()), 3),
        "profit_factor": round(float(wins / losses), 2) if losses > 0 else float("inf"),
        "max_dd_pips": round(float((eq.cummax() - eq).max()), 1),
        "avg_bars": round(float(trades["bars"].mean()), 1),
    }


def breakdown(trades: pd.DataFrame, by) -> pd.DataFrame:
    return trades.groupby(by).apply(lambda g: pd.Series(summarize(g)), include_groups=False)
