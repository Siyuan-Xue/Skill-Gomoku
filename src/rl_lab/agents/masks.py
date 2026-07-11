"""合法动作 mask 工具。

课程对照：策略 π 只需在合法动作上定义；非法动作在选动作时屏蔽，
与训练时「非法惩罚」互补（推理阶段应尽量不选非法子）。
"""

from __future__ import annotations

import numpy as np


def masked_argmax(q_values: np.ndarray, action_mask: np.ndarray) -> int:
    """在 mask==1 的动作上取 Q 最大者；若全非法则退回全局 argmax。"""
    q = np.asarray(q_values, dtype=np.float64).copy()
    mask = np.asarray(action_mask).astype(bool)
    if mask.any():
        q[~mask] = -np.inf
    return int(np.argmax(q))


def masked_epsilon_greedy(
    q_values: np.ndarray,
    action_mask: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """ε-greedy：以 ε 在合法动作中均匀探索，否则取 masked argmax。

    对应教材：探索-利用权衡；ε 衰减由训练循环控制。
    """
    mask = np.asarray(action_mask).astype(bool)
    legal = np.flatnonzero(mask)
    if legal.size == 0:
        return int(np.argmax(q_values))
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return masked_argmax(q_values, action_mask)
