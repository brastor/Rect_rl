from enum import IntEnum


class Trend(IntEnum):
    """상위 타임프레임(H4/H1) 추세 상태."""
    DOWN = -1
    RANGE = 0
    UP = 1


class Reaction(IntEnum):
    """하위 타임프레임(M15/M5) 가격 움직임에 대한 반응(= RL action space)."""
    WAIT = 0         # 관망
    BUY = 1          # 롱 진입 (추세 방향 눌림목 매수 / 상단 돌파)
    SELL = 2         # 숏 진입 (추세 방향 되돌림 매도 / 하단 이탈)
    EXIT = 3         # 보유 포지션 청산

    @property
    def direction(self) -> int:
        return {Reaction.BUY: 1, Reaction.SELL: -1}.get(self, 0)
