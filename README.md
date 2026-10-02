# Rect_rl

MT5의 **M5 / M15 / H1 / H4** 차트를 함께 관찰해서

1. **H4·H1으로 추세를 판단**하고,
2. 그 추세와 **M15·M5 가격 움직임**을 보고 **reaction**(WAIT / BUY / SELL / EXIT)을 고르는

멀티 타임프레임 의사결정 파이프라인입니다. 규칙 기반 정책과 강화학습(RL) 환경을 함께 제공합니다.

```
H4 ─┐  TrendAnalyzer (EMA 배열 + EMA 기울기 + 스윙 구조, ADX 보정)
H1 ─┴─► combine_trends ─► TrendBias (방향, 국면: aligned / pullback / emerging / range)
                                 │  허용 방향 제한
M15 ── setup   : 눌림목(EMA20±0.5ATR), 돌파(직전 20봉 고/저), 과열(EMA20에서 2ATR 이상 이격)
M5  ── trigger : 직전 봉 고가/저가 돌파 + EMA9 위/아래 + RSI 50 + 실체 비율
                                 ▼
                     ReactionSelector ─► Reaction + 사유 + 신뢰도 + 손절/목표가
```

## 추세 해석 (H4 = 주 추세, H1 = 현재 파동)

| H4    | H1    | 국면       | 허용 reaction    |
|-------|-------|------------|------------------|
| UP    | UP    | aligned    | BUY              |
| UP    | RANGE/DOWN | pullback | BUY (M15 눌림 + M5 반전 확인 후) |
| RANGE | UP    | emerging   | BUY (신뢰도 낮춤) |
| RANGE | RANGE | range      | 관망             |

DOWN은 대칭입니다. 포지션을 보유 중이면 H4/H1 추세가 반대로 바뀌거나, M15 스윙 저점(고점)을 이탈하거나, 손절가 또는 목표가에 닿을 때 EXIT 합니다.

## 룩어헤드 방지

MT5의 봉 시각은 **봉 시작 시각**입니다. 판단 시점 `t`에서는 `open_time + 기간 <= t`인 **닫힌 상위 봉만** 사용합니다(`MultiTimeframeView`). 테스트로 확인하는 항목은 다음과 같습니다.
- `t` 이후 데이터를 잘라내도 `t` 시점 피처와 결정이 같습니다.
- Oracle 레이블은 보상 계산에만 쓰이고 관측(observation)에는 들어가지 않습니다.

## 사용법

```bash
pip install -e .[dev]          # MT5 연동: pip install -e .[mt5]   (Windows + MT5 터미널)
pytest

# 백테스트 / 베이스라인 비교 (합성 데이터 또는 MT5에서 내보낸 M5 CSV)
python scripts/backtest.py
python scripts/backtest.py --csv EURUSD_M5.csv --out decisions.csv

# 실시간 관찰: M5 봉이 닫힐 때마다 H4/H1 추세와 reaction을 출력 (주문은 내지 않음)
python scripts/observe_mt5.py EURUSD
```

```python
from rect_rl import MTFPipeline
from rect_rl.data import MT5Source

frames = MT5Source("EURUSD").fetch_all()          # {'M5','M15','H1','H4'}: 닫힌 봉만
t, bias, decision = MTFPipeline().decide_latest(frames, position=0)
print(bias.direction, bias.phase, decision.reaction, decision.reason, decision.stop, decision.target)
```

## 실제 데이터 받기 (로컬 Windows + MT5 터미널)

```bash
git clone <repo> && cd Rect_rl && git checkout claude/youthful-sagan-6g1jir
pip install -e .[mt5]
python scripts/download_mt5.py --list EUR             # 브로커 심볼 이름 확인 (접미사 등)
python scripts/download_mt5.py EURUSD --years 2 --push  # data/EURUSD_{M5,M15,H1,H4}.csv 저장 후 push
python scripts/run_real_backtest.py EURUSD       # pip 단위 거래 백테스트 (스프레드 반영)
```

긴 기간을 받으려면 MT5 터미널에서 도구 > 옵션 > 차트 > '차트의 최대 바 수'를 Unlimited로 바꿔 두세요.

## 강화학습 환경 (`rect_rl.env.ReactionEnv`)

- **관측**: H4/H1 추세 피처, M15 setup 피처, M5 trigger 피처, 결합 바이어스/국면, 포지션, 평가손익
- **행동**: `Reaction` (Discrete 4)
- **보상**: `w_pnl·ΔPnL(ATR 단위) + w_oracle·R_oracle(M5 first-touch) + w_hier·R_hier(H4/H1 Oracle 정렬/역행)` 에서 비용을 뺀 값, `[-3, 3]` 클리핑
- `env.oracle_action()`: Behavioral Cloning용 교사 행동
- `env.rule_action()`: 규칙 기반 베이스라인
- `env.set_oracle_weight(w)`: PPO 단계에서 Oracle 의존도를 줄이는 데 사용

gymnasium이 설치되어 있으면 `gymnasium.Env`로 동작합니다(`pip install -e .[rl]`). 따라서 stable-baselines3 PPO 등에 바로 연결할 수 있습니다.

## 구조

```
rect_rl/
  types.py       Trend, Reaction
  indicators.py  EMA, ATR, ADX, RSI, 확정 스윙(룩어헤드 없음)
  trend.py       H4/H1 추세 판단 + 결합
  reaction.py    M15 setup / M5 trigger → reaction
  mtf.py         타임프레임 리샘플링/정렬
  pipeline.py    전체 흐름 (decide_latest / run)
  data.py        MT5 / CSV / 합성 데이터
  oracle.py      first-touch Oracle 레이블 (훈련 전용)
  env.py         RL 환경
scripts/  observe_mt5.py, backtest.py
tests/
```
