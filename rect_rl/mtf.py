"""멀티 타임프레임 정렬.

MT5 의 봉 타임스탬프는 '봉 시작 시각'이다. t 시점 의사결정에 사용할 수 있는 상위
타임프레임 봉은 `open_time + duration <= t` 인 '닫힌 봉' 뿐이다. 이 규칙을 지켜
H4/H1/M15 피처를 M5 타임라인 위에 룩어헤드 없이 붙인다.
"""
from __future__ import annotations

import pandas as pd

TIMEFRAMES: dict[str, pd.Timedelta] = {
    "M5": pd.Timedelta(minutes=5),
    "M15": pd.Timedelta(minutes=15),
    "H1": pd.Timedelta(hours=1),
    "H4": pd.Timedelta(hours=4),
}


def resample_ohlcv(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """하위 TF OHLCV 를 상위 TF 로 집계 (봉 시작 시각 라벨)."""
    rule = {"M5": "5min", "M15": "15min", "H1": "1h", "H4": "4h"}[tf]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    return df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["close"])


class MultiTimeframeView:
    """TF별 피처 프레임을 기준 TF(M5) 의 '봉 종가 시각' 타임라인에 정렬한다."""

    def __init__(self, base_tf: str = "M5"):
        self.base_tf = base_tf

    def align(self, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
        base = frames[self.base_tf]
        base_close_time = base.index + TIMEFRAMES[self.base_tf]
        out = base.add_prefix(f"{self.base_tf}_").copy()
        out.index = base_close_time
        out.index.name = "time"
        for tf, f in frames.items():
            if tf == self.base_tf:
                continue
            g = f.add_prefix(f"{tf}_").copy()
            g.index = f.index + TIMEFRAMES[tf]  # 해당 봉이 닫혀 사용 가능해지는 시각
            g = g.sort_index()
            out = pd.merge_asof(
                out.sort_index(), g, left_index=True, right_index=True, direction="backward"
            )
        return out
