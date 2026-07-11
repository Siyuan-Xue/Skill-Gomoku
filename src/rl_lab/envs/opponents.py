"""固定对手策略：把「双人博弈」收成单智能体 MDP 中的随机转移。

课程对照：
- 对手随机性 → 转移核 P 的随机性（教材中的 stochastic environment）
- 今日不做多智能体 MARL；对手视为环境的一部分
"""

from __future__ import annotations

import numpy as np

from rl_lab.game.board import Board


def random_legal_action(board: Board, rng: np.random.Generator) -> int | None:
    """在合法动作中均匀采样；无合法动作返回 None。"""
    legal = board.legal_actions()
    if not legal:
        return None
    idx = int(rng.integers(0, len(legal)))
    return legal[idx]
