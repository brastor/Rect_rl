"""Oracle(미래를 아는 교사) 레이블 — 훈련 전용. 추론 시 절대 사용 금지.

first-touch: t 봉 종가 기준 ±threshold(ATR 배수) 중 어느 쪽에 먼저 닿는가.
같은 봉에서 양쪽을 모두 터치하면 방향 불명 → 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def first_touch_labels(df: pd.DataFrame, forward: int, threshold: float | pd.Series) -> pd.Series:
    """threshold: 가격 단위 폭(스칼라 또는 봉별 시리즈, 예: k*ATR)."""
    close = df["close"].to_numpy()
    high, low = df["high"].to_numpy(), df["low"].to_numpy()
    th = np.broadcast_to(np.asarray(threshold, dtype=float), close.shape)
    n = len(close)
    labels = np.zeros(n, dtype=np.int8)
    for i in range(n - forward):
        if not np.isfinite(th[i]):
            continue
        up, dn = close[i] + th[i], close[i] - th[i]
        hi, lo = high[i + 1:i + 1 + forward], low[i + 1:i + 1 + forward]
        hit_up = np.flatnonzero(hi >= up)
        hit_dn = np.flatnonzero(lo <= dn)
        fu = hit_up[0] if hit_up.size else forward
        fd = hit_dn[0] if hit_dn.size else forward
        if fu < fd:
            labels[i] = 1
        elif fd < fu:
            labels[i] = -1
    return pd.Series(labels, index=df.index, name="oracle")


TF_ORACLE_PARAMS = {  # (forward 봉 수, ATR 배수)
    "H4": (12, 2.0),
    "H1": (20, 2.0),
    "M15": (30, 2.0),
    "M5": (36, 2.0),
}


def oracle_frames(frames: dict[str, pd.DataFrame], atr_period: int = 14) -> dict[str, pd.Series]:
    from .indicators import atr

    out = {}
    for tf, df in frames.items():
        fwd, k = TF_ORACLE_PARAMS[tf]
        out[tf] = first_touch_labels(df, fwd, k * atr(df, atr_period))
    return out


def align_oracle(oracles: dict[str, pd.Series], index: pd.DatetimeIndex, base_tf: str = "M5") -> pd.DataFrame:
    """Oracle 은 미래를 보는 레이블이므로 '현재 진행 중인' 상위 봉의 시작 시각 기준으로 붙인다.

    (보상 계산용. 관측(observation)에는 절대 포함하지 않는다.)
    """
    from .mtf import TIMEFRAMES

    base_open = index - TIMEFRAMES[base_tf]
    out = pd.DataFrame(index=index)
    for tf, s in oracles.items():
        out[f"oracle_{tf}"] = s.reindex(base_open, method="ffill").to_numpy()
    return out.fillna(0).astype(int)
