"""진단: (A) H4/H1 추세 판단의 방향 예측력, (B) M15/M5 신호의 추가 예측력.

예) python scripts/diagnose.py EURUSD --split 2026-01-01 --out reports
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rect_rl import MTFPipeline
from rect_rl.data import load_frames
from rect_rl.diagnostics import attach_touch, build_samples, win_stats

PIP = 0.0001


def table_by(df, groups: dict, split) -> pd.DataFrame:
    rows = []
    for name, mask in groups.items():
        for period, pm in (("IS", df.index < split), ("OOS", df.index >= split)):
            st = win_stats(df[mask & pm])
            rows.append({"group": name, "period": period, **st.to_dict()})
    t = pd.DataFrame(rows)
    w = t.pivot(index="group", columns="period", values=["n", "win", "z"])
    w.columns = [f"{a}_{b}" for a, b in w.columns]
    w = w.reindex(list(groups))
    for c in w.columns:
        if c.startswith("n_"):
            w[c] = w[c].astype("Int64")
        else:
            w[c] = w[c].round(3 if c.startswith("win") else 1)
    return w[["n_IS", "win_IS", "z_IS", "n_OOS", "win_OOS", "z_OOS"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol")
    ap.add_argument("--split", default="2026-01-01")
    ap.add_argument("--spread-pips", type=float, default=1.0)
    ap.add_argument("--out")
    args = ap.parse_args()
    split = pd.Timestamp(args.split)

    t0 = time.time()
    frames = load_frames(args.symbol)
    s = build_samples(frames, MTFPipeline().build(frames))
    s = s[s.valid]
    m5 = frames["M5"]
    report = [f"# {args.symbol} 신호 진단\n",
              f"기간 {s.index[0]} ~ {s.index[-1]}, IS < {args.split} <= OOS. "
              "대칭 first-touch: 우연이면 win = 0.500. z = (win-0.5)/SE (일 단위 클러스터 SE), |z|>2 면 유의.\n"]

    def emit(title, df, note=""):
        txt = f"\n## {title}\n{note}\n```\n{df.to_string()}\n```\n"
        print(txt)
        report.append(txt)

    # ---------------------------------------------------------------- A. 추세 판단
    h1 = s[s.index.minute == 0]  # H1 봉이 막 닫힌 시점만 (표본 중복 축소)
    for k in (0.5, 1.0, 2.0):
        a = attach_touch(h1, m5, "h1_atr", k, max_bars=576)
        for col in ("H4", "H1", "mom24"):
            a = a.join(attach_touch(h1.assign(_s=h1[col]), m5, "h1_atr", k, 576, side_col="_s", prefix=f"{col}_")[[f"{col}_win"]])
        bar_pips = (k * h1["h1_atr"]).mean() / PIP
        be = 0.5 + args.spread_pips / (2 * bar_pips)
        on = a.bias != 0
        groups = {
            "bias (H4+H1 결합)": on,
            "  aligned": on & (a.phase == "aligned"),
            "  pullback": on & (a.phase == "pullback"),
            "  emerging": on & (a.phase == "emerging"),
            "  strength 상위 1/3": on & (a.strength >= a.strength[on].quantile(2 / 3)),
            "  strength 하위 1/3": on & (a.strength <= a.strength[on].quantile(1 / 3)),
            "  long": a.bias > 0,
            "  short": a.bias < 0,
        }
        t = table_by(a, groups, split)
        extra = {}
        for col, label in (("H4", "H4 추세 단독"), ("H1", "H1 추세 단독"), ("mom24", "비교: 24h 모멘텀")):
            b = a.assign(win=a[f"{col}_win"])
            extra[label] = table_by(b, {label: b[col] != 0}, split).iloc[0]
        t = pd.concat([t, pd.DataFrame(extra).T])
        emit(f"A. 추세 판단 — 장벽 ±{k} H1 ATR (평균 {bar_pips:.1f} pip), 최대 48h",
             t, f"스프레드 {args.spread_pips} pip 손익분기 win ≈ {be:.3f}")

    # ---------------------------------------------------------------- B. 하위 TF 신호
    k, mb = 1.5, 288
    b = attach_touch(s[s.bias != 0], m5, "m15_atr", k, max_bars=mb)
    bar_pips = (k * b["m15_atr"]).mean() / PIP
    be = 0.5 + args.spread_pips / (2 * bar_pips)
    setup = b.pulled_back & b.trigger & b.intact
    groups = {
        "모든 bias 봉 (기준)": b.bias != 0,
        "M15 눌림": b.pulled_back,
        "M15 눌림 아님": ~b.pulled_back,
        "M5 트리거": b.trigger,
        "M15 추세 유지(EMA50)": b.intact,
        "눌림+트리거+유지 (현행 진입)": setup,
        "  └ aligned 국면": setup & (b.phase == "aligned"),
        "M15 돌파": b.breakout,
        "M15 과열 (이격 ≥ 2ATR)": b.extension >= 2,
        "M15 역방향 이격 (≤ -1ATR)": b.extension <= -1,
    }
    emit(f"B. M15/M5 신호 — 장벽 ±{k} M15 ATR (평균 {bar_pips:.1f} pip), 최대 24h, 모든 M5 봉",
         table_by(b, groups, split), f"스프레드 {args.spread_pips} pip 손익분기 win ≈ {be:.3f}")

    # ---------------------------------------------------------------- C. 평균회귀 대조
    c = attach_touch(s, m5, "m15_atr", k, max_bars=mb, side_col="fade_ext")
    agree, opp = c.fade_ext == c.bias, (c.fade_ext == -c.bias) & (c.bias != 0)
    groups = {}
    for x in (1.0, 1.5, 2.0):
        st = c.abs_ext >= x
        groups[f"|M15 이격| ≥ {x} → 반대 방향"] = st
        groups[f"  bias 와 같은 방향 (추세 중 깊은 눌림)"] = st & agree
        groups[f"  bias 와 반대 방향 (추세 역행)"] = st & opp
        groups[f"  bias 없음 (range)"] = st & (c.bias == 0)
        t = table_by(c, groups, split)
        emit(f"C{x}. M15 평균회귀 — |EMA20 이격| ≥ {x} ATR 일 때 이격 반대 방향", t,
             "추세 필터의 기여 = '같은 방향' 행과 '반대 방향'/'range' 행의 차이")
        groups = {}
    d = attach_touch(s, m5, "m15_atr", k, max_bars=mb, side_col="fade_m5")
    emit("D. M5 트리거 역매매 (트리거 반대 방향)", table_by(d, {"M5 트리거 fade": d.fade_m5 != 0}, split))

    print(f"({time.time() - t0:.0f}s)")
    if args.out:
        Path(args.out).mkdir(exist_ok=True)
        (Path(args.out) / f"{args.symbol}_diagnostics.md").write_text("".join(report))


if __name__ == "__main__":
    main()
