import numpy as np
import pandas as pd
import pytest

from rect_rl import MTFPipeline, Reaction, Trend, TrendAnalyzer, combine_trends
from rect_rl.data import frames_from_m5, synthetic_m5
from rect_rl.env import EnvConfig, ReactionEnv, rollout
from rect_rl.mtf import MultiTimeframeView
from rect_rl.oracle import first_touch_labels
from rect_rl.trend import TrendState


@pytest.fixture(scope="module")
def frames():
    return frames_from_m5(synthetic_m5(8000, seed=3))


def trending(n, step, start="2024-01-01", freq="1h"):
    idx = pd.date_range(start, periods=n, freq=freq)
    rng = np.random.default_rng(0)
    close = 1.0 + np.cumsum(step + rng.normal(0, abs(step) * 0.8, n))
    # 지그재그 파동을 섞어 스윙 구조가 생기게 한다
    close += 0.004 * np.sin(np.arange(n) / 3)
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 0.0005,
                         "low": np.minimum(open_, close) - 0.0005, "close": close}, index=idx)


# --------------------------------------------------------------- trend (H4/H1)
@pytest.mark.parametrize("step,expected", [(0.001, Trend.UP), (-0.001, Trend.DOWN)])
def test_trend_analyzer_detects_direction(step, expected):
    st = TrendAnalyzer().state(trending(300, step))
    assert st.direction == expected
    assert st.strength > 0.35


def test_trend_analyzer_flat_is_range():
    idx = pd.date_range("2024-01-01", periods=300, freq="1h")
    c = 1.0 + 0.002 * np.sin(np.arange(300) / 2)
    df = pd.DataFrame({"open": c, "high": c + 0.0005, "low": c - 0.0005, "close": c}, index=idx)
    assert TrendAnalyzer().state(df).direction == Trend.RANGE


def S(d):
    return TrendState(Trend(d), float(d), abs(float(d)))


@pytest.mark.parametrize("h4,h1,direction,phase", [
    (1, 1, Trend.UP, "aligned"),
    (1, -1, Trend.UP, "pullback"),
    (1, 0, Trend.UP, "pullback"),
    (0, -1, Trend.DOWN, "emerging"),
    (0, 0, Trend.RANGE, "range"),
    (-1, 1, Trend.DOWN, "pullback"),
])
def test_combine_trends(h4, h1, direction, phase):
    b = combine_trends(S(h4), S(h1))
    assert (b.direction, b.phase) == (direction, phase)
    if direction == Trend.UP:
        assert b.allows(Reaction.BUY) and not b.allows(Reaction.SELL)
    elif direction == Trend.DOWN:
        assert b.allows(Reaction.SELL) and not b.allows(Reaction.BUY)
    else:
        assert not b.allows(Reaction.BUY) and not b.allows(Reaction.SELL)


# --------------------------------------------------------------- MTF alignment
def test_alignment_uses_only_closed_higher_bars():
    m5 = synthetic_m5(200)
    fr = frames_from_m5(m5)
    h1 = fr["H1"][["close"]]
    table = MultiTimeframeView().align({"M5": fr["M5"][["close"]], "H1": h1})
    # 01:05 에 닫히는 M5 봉 시점에서 사용 가능한 H1 은 00:00~01:00 봉
    t = pd.Timestamp("2024-01-01 01:05")
    assert table.loc[t, "H1_close"] == h1.loc["2024-01-01 00:00", "close"]
    # 정확히 01:00 (H1 봉 종료) 에는 해당 H1 봉 사용 가능
    assert table.loc[pd.Timestamp("2024-01-01 01:00"), "H1_close"] == h1.loc["2024-01-01 00:00", "close"]
    assert pd.isna(table.loc[pd.Timestamp("2024-01-01 00:55"), "H1_close"])


def test_pipeline_has_no_lookahead(frames):
    pipe = MTFPipeline()
    full = pipe.build(frames)
    cut = pd.Timestamp(full.index[5000])
    trunc = {tf: df[df.index + pd.Timedelta(
        {"M5": "5min", "M15": "15min", "H1": "1h", "H4": "4h"}[tf]) <= cut] for tf, df in frames.items()}
    part = pipe.build(trunc)
    a, b = full.loc[cut], part.loc[cut]
    pd.testing.assert_series_equal(a, b, check_names=False, rtol=1e-9)
    assert pipe.decide(a)[1].reaction == pipe.decide(b)[1].reaction


# --------------------------------------------------------------- reaction (M15/M5)
def test_reactions_respect_trend_bias(frames):
    log = MTFPipeline().run(frames)
    entries = log[log.reaction.isin(["BUY", "SELL"])]
    assert len(entries) > 0
    assert (entries.position == 0).all()
    assert ((entries.reaction == "BUY") == (entries.bias == 1)).all()
    assert ((entries.reaction == "SELL") == (entries.bias == -1)).all()
    assert (log[log.bias == 0].reaction.isin(["WAIT", "EXIT"])).all()
    # 진입 시 손절은 항상 불리한 쪽, 목표는 유리한 쪽
    buy = entries[entries.reaction == "BUY"]
    assert (buy.stop < buy.close).all() and (buy.target > buy.close).all()
    sell = entries[entries.reaction == "SELL"]
    assert (sell.stop > sell.close).all() and (sell.target < sell.close).all()


def test_exit_only_when_in_position(frames):
    log = MTFPipeline().run(frames)
    assert (log[log.reaction == "EXIT"].position != 0).all()


# --------------------------------------------------------------- oracle / env
def test_first_touch():
    idx = pd.date_range("2024", periods=6, freq="5min")
    df = pd.DataFrame({"close": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                       "high": [1.0, 1.005, 1.02, 1.0, 1.0, 1.0],
                       "low": [1.0, 0.99, 1.0, 0.98, 1.0, 1.0]}, index=idx)
    lab = first_touch_labels(df, forward=3, threshold=0.01)
    assert lab.iloc[0] == -1   # 다음 봉 저가 0.99 가 먼저 터치
    assert lab.iloc[1] == 1    # 1.02 가 먼저
    assert lab.iloc[-1] == 0   # 미래 부족


def test_env_api_and_reward_bounds(frames):
    env = ReactionEnv(frames, EnvConfig(episode_len=300), seed=0)
    obs, info = env.reset(seed=0)
    assert obs.shape == (env.n_obs,) and np.isfinite(obs).all()
    rng = np.random.default_rng(0)
    for _ in range(300):
        obs, r, term, trunc, info = env.step(int(rng.integers(len(Reaction))))
        assert abs(r) <= env.cfg.clip and np.isfinite(obs).all()
        if term or trunc:
            break
    assert trunc


def test_observation_excludes_oracle(frames):
    env = ReactionEnv(frames, EnvConfig(episode_len=None))
    assert not any("oracle" in c for c in env.features.columns)


def test_oracle_teacher_beats_wait(frames):
    env = ReactionEnv(frames, EnvConfig(episode_len=1500), seed=1)
    wait = rollout(env, lambda e, o: Reaction.WAIT, seed=2)
    oracle = rollout(env, lambda e, o: e.oracle_action(), seed=2)
    assert oracle["reward"] > wait["reward"]


# --------------------------------------------------------------- backtest
def test_backtest_trades_are_consistent(frames):
    from rect_rl.backtest import BacktestConfig, run_backtest, summarize

    tr = run_backtest(frames)
    assert len(tr) > 0
    assert (tr.exit_time > tr.entry_time).all()
    stops = tr[tr.exit_reason == "stop"]
    assert np.allclose(stops.R, -1.0)            # 손절 = -1R (스프레드 포함 기준가)
    assert (tr[tr.exit_reason == "target"].R > 1.5).all()
    assert summarize(tr)["trades"] == len(tr)
    flip = run_backtest(frames, config=BacktestConfig(flip_direction=True))
    assert len(flip) > 0 and (flip.side == -flip.signal_side).all()


# --------------------------------------------------------------- diagnostics
def test_first_touch_and_win_stats():
    from rect_rl.diagnostics import first_touch, win_stats

    close = np.array([1.0, 1.0, 1.0, 1.0])
    high = np.array([1.0, 1.005, 1.02, 1.0])
    low = np.array([1.0, 0.99, 1.0, 0.98])
    res, bars = first_touch(high, low, close, np.array([0, 1, 3]), np.array([0.01, 0.01, 0.01]), 3)
    assert res.tolist() == [-1, 1, 0] and bars[:2].tolist() == [1, 1]
    df = pd.DataFrame({"win": [1, 0, 1, 1, np.nan], "day": [1, 1, 2, 2, 2]})
    st = win_stats(df)
    assert st["n"] == 4 and st["win"] == 0.75 and st["se"] > 0
