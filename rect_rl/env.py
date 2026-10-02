"""Reaction 선택 강화학습 환경.

관측  : H4/H1 추세 피처 + M15 setup 피처 + M5 trigger 피처 + 포지션 상태 (모두 과거 데이터만)
행동  : Reaction (WAIT / BUY / SELL / EXIT)
보상  : R = w_pnl·R_pnl + w_oracle·R_oracle + w_hier·R_hier − 비용,  clip [-3, 3]
         R_pnl    : M15 ATR 단위 평가손익 변화
         R_oracle : M5 first-touch Oracle 과의 일치 (훈련 전용, 점진 감소)
         R_hier   : 진입 방향과 H4/H1 Oracle 의 정렬 / 역행 패널티

gymnasium 이 설치되어 있으면 gymnasium.Env 로 동작하고, 없으면 같은 API 의 순수 파이썬 클래스다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .oracle import align_oracle, oracle_frames
from .pipeline import MTFPipeline
from .trend import combine_trends, state_from_row
from .types import Reaction, Trend

try:  # 선택 의존성
    import gymnasium as gym
    from gymnasium import spaces

    _Base = gym.Env
except ImportError:  # pragma: no cover
    gym = spaces = None
    _Base = object

ORACLE_TABLE = {  # (행동 방향, oracle) → 보상
    (1, 1): 1.0, (-1, -1): 1.0, (0, 0): 0.3,
    (1, -1): -1.5, (-1, 1): -1.5,
    (1, 0): -0.5, (-1, 0): -0.5,
    (0, 1): -0.3, (0, -1): -0.3,
}

PHASES = ("aligned", "pullback", "emerging", "range")


@dataclass
class EnvConfig:
    w_pnl: float = 1.0
    w_oracle: float = 0.3
    w_hier: float = 0.3
    spread_atr: float = 0.05        # 진입 비용 (M15 ATR 대비)
    invalid_penalty: float = 0.05   # 불가능한 행동 (보유 중 재진입, 무포지션 EXIT)
    contra_h4: float = -0.8
    contra_h1: float = -0.4
    match_h4: float = 0.3
    match_h1: float = 0.2
    alignment_bonus: float = 0.5
    episode_len: int | None = 2000  # None 이면 전체 구간
    clip: float = 3.0


class ReactionEnv(_Base):
    metadata = {"render_modes": []}

    def __init__(self, frames: dict[str, pd.DataFrame], config: EnvConfig | None = None,
                 pipeline: MTFPipeline | None = None, seed: int | None = None):
        self.cfg = config or EnvConfig()
        self.pipeline = pipeline or MTFPipeline()
        table = self.pipeline.build(frames)
        oracle = align_oracle(oracle_frames(frames), table.index)
        self.table = table
        self.oracle = oracle
        self.features = self._make_features(table)
        valid = self.features.notna().all(axis=1).to_numpy()
        self.valid_idx = np.flatnonzero(valid)
        self.X = self.features.fillna(0).to_numpy(np.float32)
        self.close = table["M5_close"].to_numpy()
        self.atr = table["M15_atr"].to_numpy()
        self.o_m5 = oracle["oracle_M5"].to_numpy()
        self.o_h1 = oracle["oracle_H1"].to_numpy()
        self.o_h4 = oracle["oracle_H4"].to_numpy()
        self.rng = np.random.default_rng(seed)
        self.n_obs = self.X.shape[1] + 2
        if spaces is not None:
            self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.n_obs,), dtype=np.float32)
            self.action_space = spaces.Discrete(len(Reaction))
        self._t = self._end = 0
        self.position, self.entry = 0, 0.0

    # ------------------------------------------------------------------ features
    @staticmethod
    def _make_features(t: pd.DataFrame) -> pd.DataFrame:
        f = pd.DataFrame(index=t.index)
        for tf in ("H4", "H1"):
            f[f"{tf}_score"] = t[f"{tf}_score"]
            for k in ("stack", "slope", "structure"):
                f[f"{tf}_{k}"] = t[f"{tf}_{k}"]
            f[f"{tf}_adx"] = t[f"{tf}_adx"] / 50
            f[f"{tf}_dist"] = np.tanh((t["M5_close"] - t[f"{tf}_ema_slow"]) / t[f"{tf}_atr"] / 3)
        a = t["M15_atr"]
        f["M15_ext"] = np.tanh(t["M15_extension"] / 3)
        f["M15_rsi"] = t["M15_rsi"] / 100 - 0.5
        f["M15_pull_long"], f["M15_pull_short"] = t["M15_pull_long"], t["M15_pull_short"]
        f["M15_to_high"] = np.tanh((t["M15_close"] - t["M15_range_high"]) / a)
        f["M15_to_low"] = np.tanh((t["M15_close"] - t["M15_range_low"]) / a)
        f["M15_vs_slow"] = np.tanh((t["M15_close"] - t["M15_ema_slow"]) / a / 3)
        f["M5_momentum"] = t["M5_momentum"]
        f["M5_rsi"] = t["M5_rsi"] / 100 - 0.5
        f["M5_bull"], f["M5_bear"] = t["M5_bull_trigger"], t["M5_bear_trigger"]
        # 결합된 추세 바이어스 (규칙 기반 해석도 관측으로 제공)
        biases = [combine_trends(state_from_row(r, "H4_"), state_from_row(r, "H1_"))
                  for _, r in t[[c for c in t.columns if c[:3] in ("H4_", "H1_")]].iterrows()]
        f["bias"] = [int(b.direction) for b in biases]
        for p in PHASES:
            f[f"phase_{p}"] = [float(b.phase == p) for b in biases]
        return f

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        first, last = self.valid_idx[0], self.valid_idx[-1]
        L = self.cfg.episode_len
        if L is None or last - first <= L:
            self._t, self._end = first, last
        else:
            self._t = int(self.rng.integers(first, last - L))
            self._end = self._t + L
        self.position, self.entry = 0, 0.0
        return self._obs(), self._info()

    def step(self, action):
        a = Reaction(int(action))
        t, c = self.cfg, self._t
        reward, invalid, opened = 0.0, False, 0

        if a in (Reaction.BUY, Reaction.SELL):
            if self.position == 0:
                self.position, self.entry, opened = a.direction, self.close[c], a.direction
                reward -= t.spread_atr
            else:
                invalid = True
        elif a == Reaction.EXIT:
            if self.position == 0:
                invalid = True
            self.position = 0
        reward -= t.invalid_penalty * invalid

        # Oracle: 이 시점에서 '보유하려는 방향' 과 M5 oracle 비교
        held = self.position
        r_oracle = ORACLE_TABLE[(held, int(self.o_m5[c]))]
        r_hier = self._hierarchy(opened, c) if opened else 0.0

        # 다음 봉으로 이동 → 평가손익 변화
        self._t += 1
        n = self._t
        r_pnl = held * (self.close[n] - self.close[c]) / self.atr[c] if np.isfinite(self.atr[c]) else 0.0

        reward += t.w_pnl * r_pnl + t.w_oracle * r_oracle + t.w_hier * r_hier
        reward = float(np.clip(reward, -t.clip, t.clip))
        terminated = False
        truncated = self._t >= self._end
        info = self._info() | {"r_pnl": r_pnl, "r_oracle": r_oracle, "r_hier": r_hier, "invalid": invalid}
        return self._obs(), reward, terminated, truncated, info

    def _hierarchy(self, side: int, c: int) -> float:
        t, r, hits = self.cfg, 0.0, 0
        for o, match, contra in ((self.o_h4[c], t.match_h4, t.contra_h4), (self.o_h1[c], t.match_h1, t.contra_h1)):
            if o == side:
                r += match
                hits += 1
            elif o == -side:
                r += contra
        if hits == 2:
            r += t.alignment_bonus
        return r

    def _obs(self):
        upnl = self.position * (self.close[self._t] - self.entry) / self.atr[self._t] if self.position else 0.0
        return np.concatenate([self.X[self._t], [self.position, np.tanh(upnl)]]).astype(np.float32)

    def _info(self):
        return {"time": self.table.index[self._t], "position": self.position}

    # ------------------------------------------------------------------ teachers
    def set_oracle_weight(self, w: float):
        """PPO 단계에서 Oracle 의존성을 점진적으로 줄일 때 사용."""
        self.cfg.w_oracle = w

    def oracle_action(self) -> Reaction:
        """Behavioral Cloning 용 교사 행동: H4/H1 바이어스가 허용하는 방향 중 M5 oracle 을 따른다."""
        c = self._t
        o, bias = int(self.o_m5[c]), int(self.features["bias"].iat[c])
        if self.position != 0:
            return Reaction.EXIT if o == -self.position else Reaction.WAIT
        if o != 0 and (bias == o or bias == int(Trend.RANGE) and int(self.o_h1[c]) == o):
            return Reaction.BUY if o > 0 else Reaction.SELL
        return Reaction.WAIT

    def rule_action(self) -> Reaction:
        """규칙 기반 MTFPipeline 의 결정 (베이스라인 정책)."""
        _, dec = self.pipeline.decide(self.table.iloc[self._t], self.position)
        return dec.reaction


def rollout(env: ReactionEnv, policy, seed: int = 0) -> dict:
    """policy(env, obs) → action. 한 에피소드 실행 결과 요약."""
    obs, _ = env.reset(seed=seed)
    total, pnl, trades, done = 0.0, 0.0, 0, False
    while not done:
        a = policy(env, obs)
        trades += int(Reaction(int(a)) in (Reaction.BUY, Reaction.SELL) and env.position == 0)
        obs, r, term, trunc, info = env.step(a)
        total += r
        pnl += info["r_pnl"]
        done = term or trunc
    return {"reward": total, "pnl_atr": pnl, "trades": trades}
