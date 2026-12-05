"""EURUSD 진단에서 나온 가설을 다른 통화쌍에서 '고정된 기준값' 으로 한 번만 검증한다.

가설 (2026-12 EURUSD 진단에서 사전 고정 — 이 파일의 기준값은 검증 결과를 보고 바꾸지 말 것)
  H1  추세 중 깊은 눌림 되돌림 : |M15 EMA20 이격| ≥ 1.5 ATR, 되돌림 방향 = H4/H1 bias 방향 → win > 0.5
  H2  위와 같고 이격 ≥ 2.0 ATR                                                   → win > 0.5
  H3  M5 트리거 역매매 (직전 봉 돌파의 반대 방향)                                → win > 0.5
  H4  현행 진입 (M15 눌림 + M5 트리거 + 추세 유지) 은 우위 없음                  → win ≤ 0.5
  H5  H4/H1 bias 단독은 예측력 없음 (H1 봉 종가 시점, ±2 H1 ATR)                 → win ≈ 0.5
측정: 대칭 first-touch (±1.5 M15 ATR, 최대 24h). 손익분기 win = 0.5 + 스프레드/(2·장벽) (표본별 평균).

예) python scripts/validate_pairs.py GBPUSD USDJPY --out reports
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rect_rl import MTFPipeline
from rect_rl.data import load_frames
from rect_rl.diagnostics import attach_touch, build_samples, win_stats

EXT_1, EXT_2 = 1.5, 2.0
K_M15, MAX_M15 = 1.5, 288
K_H1, MAX_H1 = 2.0, 576


def pip_size(symbol: str) -> float:
    s = symbol.upper()
    if "JPY" in s:
        return 0.01
    if s.startswith(("XAU", "GOLD")):
        return 0.1
    return 0.0001


def row(name, df, spread_px, barrier_px, expect):
    st = win_stats(df)
    m = df["win"].notna()
    be = 0.5 + float(np.nanmean(spread_px[df.index][m] / (2 * barrier_px[df.index][m]))) if m.any() else np.nan
    ok = {"gt": st["z"] > 2, "le": st["win"] <= 0.5 or st["z"] < 2, "eq": abs(st["z"]) < 2}[expect]
    return {"hypothesis": name, "n": int(st["n"]), "days": int(st["days"]), "win": round(st["win"], 3),
            "z": round(st["z"], 1), "breakeven": round(be, 3), "beats_cost": bool(st["win"] > be),
            "expected": {"gt": "win>0.5", "le": "win≤0.5", "eq": "≈0.5"}[expect], "replicated": bool(ok)}


def validate(symbol: str, data_dir: str) -> pd.DataFrame:
    frames = load_frames(symbol, data_dir)
    m5 = frames["M5"]
    pip = pip_size(symbol)
    s = build_samples(frames, MTFPipeline().build(frames))
    s = s[s.valid]
    close_t = m5.index + pd.Timedelta("5min")
    spread = (pd.Series(m5["spread"].to_numpy() * pip / 10, index=close_t) if "spread" in m5
              else pd.Series(pip, index=close_t)).reindex(s.index)
    b15 = K_M15 * s["m15_atr"]

    out = []
    c = attach_touch(s, m5, "m15_atr", K_M15, MAX_M15, side_col="fade_ext")
    for name, x in (("H1 깊은 눌림 ≥1.5", EXT_1), ("H2 깊은 눌림 ≥2.0", EXT_2)):
        out.append(row(name, c[(c.abs_ext >= x) & (c.fade_ext == c.bias) & (c.bias != 0)], spread, b15, "gt"))
    d = attach_touch(s, m5, "m15_atr", K_M15, MAX_M15, side_col="fade_m5")
    out.append(row("H3 M5 트리거 역매매", d[d.fade_m5 != 0], spread, b15, "gt"))
    e = attach_touch(s[s.bias != 0], m5, "m15_atr", K_M15, MAX_M15)
    out.append(row("H4 현행 진입", e[e.pulled_back & e.trigger & e.intact], spread, b15, "le"))
    h = s[(s.index.minute == 0) & (s.bias != 0)]
    f = attach_touch(h, m5, "h1_atr", K_H1, MAX_H1)
    out.append(row("H5 bias 단독 (H1 시점)", f, spread, K_H1 * s["h1_atr"], "eq"))
    t = pd.DataFrame(out).set_index("hypothesis")
    t.insert(0, "period", f"{m5.index[0]:%Y-%m-%d}~{m5.index[-1]:%Y-%m-%d}")
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbols", nargs="+")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out")
    args = ap.parse_args()
    parts = []
    for sym in args.symbols:
        t = validate(sym, args.data_dir)
        print(f"\n== {sym} ==\n{t.to_string()}")
        parts.append(f"## {sym}\n```\n{t.to_string()}\n```\n")
    if args.out:
        Path(args.out).mkdir(exist_ok=True)
        name = "_".join(args.symbols)
        (Path(args.out) / f"validate_{name}.md").write_text(
            "# 다른 통화쌍 고정 가설 검증\n\n" + (__doc__ or "") + "\n" + "\n".join(parts))


if __name__ == "__main__":
    main()
