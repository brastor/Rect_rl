"""H4/H1 추세 → M15/M5 reaction 전체 흐름."""
from __future__ import annotations

import pandas as pd

from .mtf import MultiTimeframeView
from .reaction import ReactionDecision, ReactionSelector
from .trend import TrendAnalyzer, TrendBias, combine_trends, state_from_row
from .types import Reaction


class MTFPipeline:
    def __init__(self, trend: TrendAnalyzer | None = None, selector: ReactionSelector | None = None):
        self.trend = trend or TrendAnalyzer()
        self.selector = selector or ReactionSelector()
        self.view = MultiTimeframeView("M5")

    def build(self, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """TF별 피처를 계산해 M5 종가 시각 타임라인으로 정렬한 테이블."""
        feats = {
            "H4": self.trend.features(frames["H4"]),
            "H1": self.trend.features(frames["H1"]),
            "M15": self.selector.m15_features(frames["M15"]),
            "M5": self.selector.m5_features(frames["M5"]),
        }
        return self.view.align(feats)

    @staticmethod
    def bias_at(row: pd.Series) -> TrendBias:
        return combine_trends(state_from_row(row, "H4_"), state_from_row(row, "H1_"))

    @staticmethod
    def _trend(row: pd.Series, tf: str) -> int:
        v = row[f"{tf}_trend"]
        return int(v) if pd.notna(v) else 0

    def decide(self, row: pd.Series, position: int = 0) -> tuple[TrendBias, ReactionDecision]:
        bias = self.bias_at(row)
        return bias, self.selector.decide(row, bias, position)

    def decide_latest(self, frames: dict[str, pd.DataFrame], position: int = 0):
        table = self.build(frames)
        return (table.index[-1], *self.decide(table.iloc[-1], position))

    def run(self, frames: dict[str, pd.DataFrame], track_position: bool = True) -> pd.DataFrame:
        """전 구간 순차 의사결정. track_position=True 면 BUY/SELL/EXIT 로 가상 포지션을 갱신한다."""
        table = self.build(frames)
        records, pos, stop, target = [], 0, None, None
        for t, row in table.iterrows():
            bias, dec = self.decide(row, pos)
            if track_position and pos != 0 and dec.reaction == Reaction.WAIT:
                px = row["M5_close"]
                if stop is not None and (px - stop) * pos <= 0:
                    dec = ReactionDecision(Reaction.EXIT, "손절가 도달")
                elif target is not None and (px - target) * pos >= 0:
                    dec = ReactionDecision(Reaction.EXIT, "목표가 도달")
            records.append({
                "time": t, "H4": self._trend(row, "H4"), "H1": self._trend(row, "H1"),
                "bias": int(bias.direction), "phase": bias.phase, "position": pos,
                "reaction": dec.reaction.name, "reason": dec.reason, "confidence": dec.confidence,
                "stop": dec.stop, "target": dec.target, "close": row["M5_close"],
            })
            if track_position:
                if dec.reaction in (Reaction.BUY, Reaction.SELL):
                    pos, stop, target = dec.reaction.direction, dec.stop, dec.target
                elif dec.reaction == Reaction.EXIT:
                    pos, stop, target = 0, None, None
        return pd.DataFrame(records).set_index("time")
