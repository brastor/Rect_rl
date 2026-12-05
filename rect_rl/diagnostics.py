"""신호 진단: 추세 판단 / 하위 TF 신호가 '방향' 을 맞히는가.

측정 방식: 대칭 first-touch
  시점 t 의 종가에서 ±barrier 중 어느 쪽에 먼저 닿는지 (이후 M5 고가/저가로 판정, 최대 max_bars).
  방향 신호 side(+1/-1) 와 같은 쪽에 먼저 닿으면 win. 대칭이므로 우연이면 win rate = 50%.
  진입/청산 규칙과 손익비의 영향을 제거하고 '방향 예측력' 만 본다.

표준오차는 같은 날의 표본끼리 강하게 상관되므로 일(day) 단위 클러스터로 계산한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pipeline import MTFPipeline
from .trend import combine_trends, state_from_row


def first_touch(high: np.ndarray, low: np.ndarray, close: np.ndarray, pos: np.ndarray,
                barrier: np.ndarray, max_bars: int) -> tuple[np.ndarray, np.ndarray]:
    """pos[i] 봉 종가 기준 ±barrier[i]. 반환: (+1 위 먼저 / -1 아래 먼저 / 0 미도달·동시, 도달 봉 수)."""
    n = len(close)
    out = np.zeros(len(pos), dtype=np.int8)
    bars = np.full(len(pos), max_bars, dtype=np.int32)
    for j, (p, b) in enumerate(zip(pos, barrier)):
        if not np.isfinite(b) or b <= 0 or p + 1 >= n:
            continue
        hi = high[p + 1:p + 1 + max_bars] >= close[p] + b
        lo = low[p + 1:p + 1 + max_bars] <= close[p] - b
        fu = hi.argmax() if hi.any() else max_bars
        fd = lo.argmax() if lo.any() else max_bars
        if fu < fd:
            out[j], bars[j] = 1, fu + 1
        elif fd < fu:
            out[j], bars[j] = -1, fd + 1
    return out, bars


def win_stats(df: pd.DataFrame, win_col: str = "win", day_col: str = "day") -> pd.Series:
    """win rate 와 일 단위 클러스터 표준오차. 미도달(NaN) 은 제외."""
    d = df.dropna(subset=[win_col])
    n = len(d)
    if n == 0:
        return pd.Series({"n": 0, "days": 0, "win": np.nan, "se": np.nan, "z": np.nan})
    p = d[win_col].mean()
    g = d.groupby(day_col)[win_col].agg(["sum", "count"])
    se = np.sqrt(((g["sum"] - g["count"] * p) ** 2).sum()) / n
    return pd.Series({"n": n, "days": len(g), "win": p, "se": se, "z": (p - 0.5) / se if se > 0 else np.nan})


def build_samples(frames: dict[str, pd.DataFrame], table: pd.DataFrame | None = None,
                  pipeline: MTFPipeline | None = None) -> pd.DataFrame:
    """M5 각 봉의 추세/신호 상태 (모두 t 시점까지의 정보)."""
    pipe = pipeline or MTFPipeline()
    if table is None:
        table = pipe.build(frames)
    cols = [c for c in table.columns if c[:3] in ("H4_", "H1_")]
    biases = [combine_trends(state_from_row(r, "H4_"), state_from_row(r, "H1_")) for _, r in table[cols].iterrows()]
    s = pd.DataFrame(index=table.index)
    s["pos"] = np.arange(len(table))
    s["day"] = table.index.normalize()
    s["H4"] = table["H4_trend"].fillna(0).astype(int)
    s["H1"] = table["H1_trend"].fillna(0).astype(int)
    s["bias"] = [int(b.direction) for b in biases]
    s["phase"] = [b.phase for b in biases]
    s["strength"] = [b.strength for b in biases]
    side = s["bias"]
    s["pulled_back"] = np.where(side > 0, table["M15_pull_long"], np.where(side < 0, table["M15_pull_short"], 0)) > 0
    s["trigger"] = np.where(side > 0, table["M5_bull_trigger"], np.where(side < 0, table["M5_bear_trigger"], 0)) > 0
    s["intact"] = (table["M15_close"] - table["M15_ema_slow"]) * side > 0
    s["breakout"] = np.where(side > 0, table["M15_close"] > table["M15_range_high"],
                             np.where(side < 0, table["M15_close"] < table["M15_range_low"], False))
    s["extension"] = table["M15_extension"] * side
    s["abs_ext"] = table["M15_extension"].abs()
    s["fade_ext"] = -np.sign(table["M15_extension"]).fillna(0).astype(int)   # M15 이격 반대 (평균회귀)
    s["fade_m5"] = np.where(table["M5_bull_trigger"] > 0, -1, np.where(table["M5_bear_trigger"] > 0, 1, 0))
    s["m15_atr"] = table["M15_atr"]
    s["h1_atr"] = table["H1_atr"]
    # 비교용 단순 신호: 직전 24시간 모멘텀 방향
    s["mom24"] = np.sign(table["M5_close"] - table["M5_close"].shift(288)).fillna(0).astype(int)
    s["valid"] = table[["H4_ema_slow", "H1_ema_slow", "M15_ema_slow", "M15_atr"]].notna().all(axis=1)
    return s


def attach_touch(s: pd.DataFrame, m5: pd.DataFrame, atr_col: str, k: float, max_bars: int,
                 side_col: str = "bias", prefix: str = "") -> pd.DataFrame:
    """side_col 방향 기준 first-touch 결과(win: 1/0/NaN)를 붙인다."""
    out = s.copy()
    res, bars = first_touch(m5["high"].to_numpy(), m5["low"].to_numpy(), m5["close"].to_numpy(),
                            s["pos"].to_numpy(), (k * s[atr_col]).to_numpy(), max_bars)
    side = s[side_col].to_numpy()
    win = np.where(res == 0, np.nan, (res == side).astype(float))
    win[side == 0] = np.nan
    out[f"{prefix}win"] = win
    out[f"{prefix}bars"] = bars
    return out
