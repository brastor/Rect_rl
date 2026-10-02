"""M15 / M5 가격 움직임 관찰 → reaction 선택.

역할 분담
  H4/H1 (TrendBias) : 어느 방향으로만 거래할지 (허용 방향)
  M15  (setup)      : 지금이 진입할 만한 '자리'인가 — 눌림목 / 돌파 / 과열
  M5   (trigger)    : 그 자리에서 실제 반전·재개 움직임이 나왔는가
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .indicators import atr, confirmed_swings, ema, rsi
from .trend import TrendBias
from .types import Reaction, Trend


@dataclass
class ReactionConfig:
    m15_ema: int = 20
    m15_ema_slow: int = 50
    pullback_atr: float = 0.5       # EMA20 ± 0.5 ATR 이내 접근 = 눌림
    pullback_window: int = 3        # 최근 3봉 이내 눌림 발생
    breakout_window: int = 20
    overextended_atr: float = 2.0   # EMA20 에서 2 ATR 이상 이격 = 추격 금지
    m5_ema: int = 9
    stop_buffer_atr: float = 0.2
    min_stop_atr: float = 1.0       # 손절폭 하한 (M15 ATR 배수)
    structure_exit: bool = True     # M15 스윙 이탈 시 EXIT
    allowed_phases: tuple = ("aligned", "pullback", "emerging")
    reward_risk: float = 2.0
    min_confidence: float = 0.0


@dataclass
class ReactionDecision:
    reaction: Reaction
    reason: str
    confidence: float = 0.0
    stop: float | None = None
    target: float | None = None
    details: dict = field(default_factory=dict)


class ReactionSelector:
    def __init__(self, config: ReactionConfig | None = None):
        self.cfg = config or ReactionConfig()

    # ------------------------------------------------------------------ features
    def m15_features(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.cfg
        out = pd.DataFrame(index=df.index)
        e, es, a = ema(df["close"], c.m15_ema), ema(df["close"], c.m15_ema_slow), atr(df, 14)
        out["close"], out["ema"], out["ema_slow"], out["atr"] = df["close"], e, es, a
        out["rsi"] = rsi(df["close"], 14)
        # 눌림: 최근 N봉 저가(고가)가 EMA 밴드에 닿음
        out["pull_long"] = ((df["low"] - (e + c.pullback_atr * a)) <= 0).rolling(c.pullback_window).max().fillna(0)
        out["pull_short"] = ((df["high"] - (e - c.pullback_atr * a)) >= 0).rolling(c.pullback_window).max().fillna(0)
        out["recent_low"] = df["low"].rolling(c.pullback_window + 2).min()
        out["recent_high"] = df["high"].rolling(c.pullback_window + 2).max()
        # 돌파 기준은 현재 봉을 제외한 직전 N봉
        out["range_high"] = df["high"].shift(1).rolling(c.breakout_window).max()
        out["range_low"] = df["low"].shift(1).rolling(c.breakout_window).min()
        sh, sl = confirmed_swings(df, 2)
        out["swing_high"], out["swing_low"] = sh.ffill(), sl.ffill()
        out["extension"] = (df["close"] - e) / a
        return out

    def m5_features(self, df: pd.DataFrame) -> pd.DataFrame:
        c = self.cfg
        out = pd.DataFrame(index=df.index)
        e = ema(df["close"], c.m5_ema)
        r = rsi(df["close"], 14)
        out["close"], out["ema"], out["rsi"], out["atr"] = df["close"], e, r, atr(df, 14)
        prev_h, prev_l = df["high"].shift(1), df["low"].shift(1)
        body = (df["close"] - df["open"]) / (df["high"] - df["low"]).replace(0, np.nan)
        out["bull_trigger"] = ((df["close"] > prev_h) & (df["close"] > e) & (r > 50) & (body > 0.3)).astype(float)
        out["bear_trigger"] = ((df["close"] < prev_l) & (df["close"] < e) & (r < 50) & (body < -0.3)).astype(float)
        out["momentum"] = np.tanh((df["close"] - e) / out["atr"])
        return out

    # ------------------------------------------------------------------ decision
    def decide(self, row: pd.Series, bias: TrendBias, position: int = 0) -> ReactionDecision:
        """row: MultiTimeframeView 로 정렬된 한 시점 (M5_*, M15_* 컬럼 포함)."""
        warm = ["M15_atr", "M5_atr", "M15_ema_slow", "H1_ema_slow", "H4_ema_slow"]
        if row.reindex(warm).isna().any():
            return ReactionDecision(Reaction.WAIT, "warmup")

        if position != 0:
            return self._manage(row, bias, position)

        if bias.direction == Trend.RANGE:
            return ReactionDecision(Reaction.WAIT, f"H4/H1 {bias.phase}: 방향 없음")

        if bias.phase not in self.cfg.allowed_phases:
            return ReactionDecision(Reaction.WAIT, f"{bias.phase} 국면 진입 제외")

        side = int(bias.direction)  # +1 long, -1 short
        sfx = "long" if side > 0 else "short"
        ext = float(row["M15_extension"]) * side
        if ext >= self.cfg.overextended_atr:
            return ReactionDecision(Reaction.WAIT, "M15 과열(EMA 이격 과다) — 추격 금지", details={"extension": ext})

        trend_intact = (row["M15_close"] - row["M15_ema_slow"]) * side > 0
        trigger = row["M5_bull_trigger" if side > 0 else "M5_bear_trigger"] > 0
        pulled_back = row[f"M15_pull_{sfx}"] > 0
        broke_out = (row["M15_close"] > row["M15_range_high"]) if side > 0 else (row["M15_close"] < row["M15_range_low"])

        setup = None
        if pulled_back and trend_intact and trigger:
            setup = "pullback"
        elif broke_out and bias.phase in ("aligned", "emerging") and row["M5_momentum"] * side > 0:
            setup = "breakout"
        if setup is None:
            waiting = "눌림 대기" if not pulled_back else ("M5 트리거 대기" if not trigger else "M15 구조 훼손")
            return ReactionDecision(Reaction.WAIT, f"{bias.phase} {sfx}: {waiting}")

        conf = self._confidence(bias, setup, row, side)
        if conf < self.cfg.min_confidence:
            return ReactionDecision(Reaction.WAIT, f"{setup} 신뢰도 부족 ({conf:.2f})")

        entry = float(row["M5_close"])
        a = float(row["M15_atr"])
        if side > 0:
            stop = float(min(row["M15_recent_low"], entry - self.cfg.min_stop_atr * a)) - self.cfg.stop_buffer_atr * a
        else:
            stop = float(max(row["M15_recent_high"], entry + self.cfg.min_stop_atr * a)) + self.cfg.stop_buffer_atr * a
        target = entry + self.cfg.reward_risk * (entry - stop)
        reaction = Reaction.BUY if side > 0 else Reaction.SELL
        return ReactionDecision(
            reaction, f"{bias.phase} {sfx}: M15 {setup} + M5 확인", conf, stop, target,
            details={"setup": setup, "extension": ext},
        )

    def _manage(self, row: pd.Series, bias: TrendBias, position: int) -> ReactionDecision:
        if bias.direction == Trend(-position):
            return ReactionDecision(Reaction.EXIT, "H4/H1 추세가 포지션 반대로 전환")
        swing = row["M15_swing_low"] if position > 0 else row["M15_swing_high"]
        if self.cfg.structure_exit and pd.notna(swing) and (row["M15_close"] - swing) * position < 0:
            return ReactionDecision(Reaction.EXIT, "M15 구조 이탈 (스윙 돌파)")
        if bias.direction == Trend.RANGE and row["M5_bear_trigger" if position > 0 else "M5_bull_trigger"] > 0:
            return ReactionDecision(Reaction.EXIT, "추세 소멸 + M5 반대 트리거")
        return ReactionDecision(Reaction.WAIT, "보유 유지")

    @staticmethod
    def _confidence(bias: TrendBias, setup: str, row: pd.Series, side: int) -> float:
        phase_w = {"aligned": 1.0, "pullback": 0.8, "emerging": 0.6}.get(bias.phase, 0.0)
        setup_w = 1.0 if setup == "pullback" else 0.8
        rsi_ok = 1.0 if 40 <= (row["M15_rsi"] if side > 0 else 100 - row["M15_rsi"]) <= 70 else 0.8
        return float(np.clip((0.5 + 0.5 * bias.strength) * phase_w * setup_w * rsi_ok, 0, 1))
