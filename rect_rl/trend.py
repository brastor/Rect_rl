"""H4 / H1 추세 판단.

각 타임프레임에서 세 가지 근거를 합산해 추세 점수를 만든다.
  1) EMA 배열   : fast EMA 가 slow EMA 위/아래 (간격/ATR)
  2) EMA 기울기 : slow EMA 의 최근 기울기 (ATR 정규화)
  3) 시장 구조  : 확정 스윙 고/저점의 HH·HL / LH·LL
ADX 가 낮으면(추세 약함) 점수를 RANGE 쪽으로 수축시킨다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .indicators import adx, atr, confirmed_swings, ema
from .types import Reaction, Trend


@dataclass
class TrendConfig:
    fast: int = 20
    slow: int = 50
    slope_lookback: int = 5
    swing_k: int = 3
    adx_period: int = 14
    adx_trending: float = 20.0
    w_stack: float = 0.35
    w_slope: float = 0.35
    w_structure: float = 0.30
    threshold: float = 0.35   # |score| 가 이 값 이상이면 UP/DOWN


@dataclass
class TrendState:
    direction: Trend
    score: float               # [-1, 1]
    strength: float            # [0, 1]
    components: dict = field(default_factory=dict)


class TrendAnalyzer:
    def __init__(self, config: TrendConfig | None = None):
        self.cfg = config or TrendConfig()

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        """봉별 추세 피처/점수 (t 시점 값은 t 봉 종가까지만 사용)."""
        c = self.cfg
        out = pd.DataFrame(index=df.index)
        ef, es = ema(df["close"], c.fast), ema(df["close"], c.slow)
        a = atr(df, 14)
        out["atr"] = a
        out["ema_fast"], out["ema_slow"] = ef, es

        stack = np.tanh((ef - es) / a)  # EMA 간격을 ATR 로 정규화 (붙어 있으면 0 근처)
        slope = (es - es.shift(c.slope_lookback)) / (a * c.slope_lookback)
        slope_n = np.tanh(slope * 5)

        sh, sl = confirmed_swings(df, c.swing_k)
        sh_last = sh.ffill()
        sl_last = sl.ffill()
        sh_prev = sh.dropna().shift(1).reindex(df.index).ffill()
        sl_prev = sl.dropna().shift(1).reindex(df.index).ffill()
        hh = np.sign(sh_last - sh_prev).fillna(0)
        hl = np.sign(sl_last - sl_prev).fillna(0)
        structure = ((hh + hl) / 2).clip(-1, 1)

        trend_adx = adx(df, c.adx_period)
        adx_factor = (trend_adx / c.adx_trending).clip(upper=1.0).fillna(0)

        raw = c.w_stack * stack + c.w_slope * slope_n + c.w_structure * structure
        score = (raw * (0.5 + 0.5 * adx_factor)).clip(-1, 1)

        out["stack"], out["slope"], out["structure"] = stack, slope_n, structure
        out["adx"] = trend_adx
        out["swing_high"], out["swing_low"] = sh_last, sl_last
        out["score"] = score
        out["trend"] = np.select(
            [score >= c.threshold, score <= -c.threshold], [int(Trend.UP), int(Trend.DOWN)], int(Trend.RANGE)
        )
        out.loc[es.isna(), "trend"] = int(Trend.RANGE)
        out["strength"] = score.abs().fillna(0)
        return out

    def state(self, df: pd.DataFrame) -> TrendState:
        """마지막 (확정) 봉 기준 추세 상태."""
        row = self.features(df).iloc[-1]
        return state_from_row(row)


def state_from_row(row: pd.Series, prefix: str = "") -> TrendState:
    score = float(np.nan_to_num(row[f"{prefix}score"]))
    trend = row[f"{prefix}trend"]
    return TrendState(
        direction=Trend(int(trend)) if pd.notna(trend) else Trend.RANGE,
        score=score,
        strength=abs(score),
        components={k: float(row[f"{prefix}{k}"]) for k in ("stack", "slope", "structure", "adx")},
    )


@dataclass
class TrendBias:
    """H4 + H1 결합 결과. 하위 타임프레임 reaction 선택의 '허용 방향'을 결정한다."""
    direction: Trend
    phase: str          # aligned / pullback / emerging / range
    strength: float
    allowed: tuple[Reaction, ...]

    def allows(self, reaction: Reaction) -> bool:
        return reaction in self.allowed


def combine_trends(h4: TrendState, h1: TrendState) -> TrendBias:
    """H4 를 주 추세, H1 을 파동(현재 국면)으로 해석한다.

    | H4    | H1    | 해석                         | 허용          |
    |-------|-------|------------------------------|---------------|
    | UP    | UP    | aligned  : 추세 진행          | BUY           |
    | UP    | RANGE | pullback : 추세 중 숨고르기   | BUY (눌림 확인)|
    | UP    | DOWN  | pullback : 추세 중 조정       | BUY (반전 확인)|
    | RANGE | UP    | emerging : 신규 추세 태동     | BUY           |
    | RANGE | RANGE | range                        | 없음 (관망)   |
    (DOWN 은 대칭)
    """
    strength = float(np.clip(0.6 * h4.strength + 0.4 * h1.strength, 0, 1))
    d4, d1 = h4.direction, h1.direction
    if d4 != Trend.RANGE:
        side = Reaction.BUY if d4 == Trend.UP else Reaction.SELL
        phase = "aligned" if d1 == d4 else "pullback"
        return TrendBias(d4, phase, strength, (Reaction.WAIT, Reaction.EXIT, side))
    if d1 != Trend.RANGE:
        side = Reaction.BUY if d1 == Trend.UP else Reaction.SELL
        return TrendBias(d1, "emerging", strength * 0.7, (Reaction.WAIT, Reaction.EXIT, side))
    return TrendBias(Trend.RANGE, "range", strength, (Reaction.WAIT, Reaction.EXIT))
