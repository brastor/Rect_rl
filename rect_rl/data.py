"""OHLCV 데이터 소스: MT5 터미널 / CSV / 합성 데이터."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .mtf import resample_ohlcv

MT5_TIMEFRAME_NAMES = {"M5": "TIMEFRAME_M5", "M15": "TIMEFRAME_M15", "H1": "TIMEFRAME_H1", "H4": "TIMEFRAME_H4"}


def _rates_to_df(rates) -> pd.DataFrame:
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("time").rename(columns={"tick_volume": "volume"})
    return df[["open", "high", "low", "close", "volume"]].astype(float)


class MT5Source:
    """MetaTrader5 파이썬 패키지(Windows + 실행 중인 터미널 필요)로 봉 데이터를 가져온다."""

    def __init__(self, symbol: str, login: int | None = None, password: str | None = None,
                 server: str | None = None, path: str | None = None):
        import MetaTrader5 as mt5  # noqa: N813  (선택 의존성)

        self.mt5 = mt5
        self.symbol = symbol
        kwargs = {k: v for k, v in dict(login=login, password=password, server=server, path=path).items() if v}
        if not mt5.initialize(**kwargs):
            raise RuntimeError(f"MT5 initialize 실패: {mt5.last_error()}")
        if not mt5.symbol_select(symbol, True):
            raise RuntimeError(f"심볼 선택 실패: {symbol}")

    def fetch(self, tf: str, count: int, include_forming: bool = False) -> pd.DataFrame:
        """최근 count 개의 봉. 기본적으로 형성 중인 현재 봉(pos 0)은 제외한다."""
        start = 0 if include_forming else 1
        rates = self.mt5.copy_rates_from_pos(self.symbol, getattr(self.mt5, MT5_TIMEFRAME_NAMES[tf]), start, count)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"{self.symbol} {tf} 데이터 없음: {self.mt5.last_error()}")
        return _rates_to_df(rates)

    def fetch_all(self, counts: dict[str, int] | None = None) -> dict[str, pd.DataFrame]:
        counts = counts or {"M5": 2000, "M15": 1000, "H1": 600, "H4": 400}
        return {tf: self.fetch(tf, n) for tf, n in counts.items()}

    def shutdown(self):
        self.mt5.shutdown()


def load_csv(path: str) -> pd.DataFrame:
    """MT5 '내보내기' CSV(탭 구분, <DATE> <TIME> ...) 또는 time,open,high,low,close[,volume] CSV."""
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip("<>").lower() for c in df.columns]
    if "date" in df.columns and "time" in df.columns:
        df["time"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str))
    else:
        df["time"] = pd.to_datetime(df["time"])
    if "volume" not in df.columns:
        df["volume"] = df.get("tickvol", 0)
    return df.set_index("time")[["open", "high", "low", "close", "volume"]].astype(float).sort_index()


def load_frames(symbol: str, data_dir: str = "data") -> dict[str, pd.DataFrame]:
    """data/{symbol}_{TF}.csv 를 읽는다. M5 외 TF 파일이 없으면 M5 에서 리샘플링한다."""
    from pathlib import Path

    d = Path(data_dir)
    m5 = load_csv(str(d / f"{symbol}_M5.csv"))
    frames = frames_from_m5(m5)
    for tf in ("M15", "H1", "H4"):
        p = d / f"{symbol}_{tf}.csv"
        if p.exists():
            frames[tf] = load_csv(str(p))
    return frames


def frames_from_m5(m5: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """M5 하나로 M15/H1/H4 를 만들어 4개 TF 세트를 구성."""
    return {"M5": m5, "M15": resample_ohlcv(m5, "M15"), "H1": resample_ohlcv(m5, "H1"), "H4": resample_ohlcv(m5, "H4")}


def synthetic_m5(n: int = 20_000, seed: int = 0, start: str = "2024-01-01", price: float = 1.10,
                 vol: float = 0.0004, regime_len: int = 600, drift: float = 0.00012) -> pd.DataFrame:
    """추세/횡보 레짐이 번갈아 나타나는 합성 M5 OHLC (테스트·데모용)."""
    rng = np.random.default_rng(seed)
    n_reg = n // regime_len + 1
    regimes = rng.choice([-1, 0, 1], size=n_reg, p=[0.35, 0.3, 0.35])
    mu = np.repeat(regimes, regime_len)[:n] * drift
    rets = mu + rng.standard_t(5, size=n) * vol / np.sqrt(5 / 3)
    close = price * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[price], close[:-1]])
    wick = np.abs(rng.normal(0, vol * 0.6, size=(2, n))) * close
    high = np.maximum(open_, close) + wick[0]
    low = np.minimum(open_, close) - wick[1]
    idx = pd.date_range(start, periods=n, freq="5min")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.integers(50, 500, size=n).astype(float)}, index=idx)
