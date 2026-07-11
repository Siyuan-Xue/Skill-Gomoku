"""蒙特卡洛评估：用大量完整对局的采样平均估计策略表现。

课程对照：
- 回报 G：一局从开始到结束的累计奖励（本环境稀疏，G 常等于终局 r）
- 蒙特卡洛估计：V̂ ≈ (1/N) Σ_i G_i ，无 TD bootstrap
- 与 Q-learning/DQN 的「边交互边 TD 更新」形成对照：这里只评估、不学习
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from rl_lab.envs.gomoku_env import GomokuEnv  # noqa: F401  # 类型与工厂用


class PolicyFn(Protocol):
    def __call__(self, obs: np.ndarray, action_mask: np.ndarray) -> int: ...


@dataclass
class MCResult:
    n_episodes: int
    wins: int
    losses: int
    draws: int
    mean_return: float
    win_rate: float
    loss_rate: float
    draw_rate: float


def mc_evaluate(
    env: GomokuEnv,
    policy: PolicyFn,
    n_episodes: int = 500,
    seed: int | None = 0,
) -> MCResult:
    """对固定 policy 跑 n_episodes 局，统计胜负平与平均回报。

    注意：这是「评估用蒙特卡洛」，不是 MC 控制算法（如 MC ES）。
    """
    if seed is not None:
        env.reset(seed=seed)

    wins = losses = draws = 0
    returns: list[float] = []

    for i in range(n_episodes):
        obs, info = env.reset(seed=None if seed is None else seed + i + 1)
        done = False
        ep_ret = 0.0
        while not done:
            mask = info["action_mask"]
            action = policy(obs, mask)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_ret += float(reward)
            done = terminated or truncated
        returns.append(ep_ret)
        # 稀疏奖励下：+1 胜，-1 负（含非法），0 平
        if ep_ret > 0:
            wins += 1
        elif ep_ret < 0:
            losses += 1
        else:
            draws += 1

    n = n_episodes
    mean_ret = float(np.mean(returns)) if returns else 0.0
    return MCResult(
        n_episodes=n,
        wins=wins,
        losses=losses,
        draws=draws,
        mean_return=mean_ret,
        win_rate=wins / n,
        loss_rate=losses / n,
        draw_rate=draws / n,
    )


def random_policy_factory(rng: np.random.Generator) -> PolicyFn:
    def policy(obs: np.ndarray, action_mask: np.ndarray) -> int:
        legal = np.flatnonzero(action_mask)
        if legal.size == 0:
            return 0
        return int(rng.choice(legal))

    return policy


def make_tabular_policy(agent, explore: bool = False) -> PolicyFn:
    from rl_lab.agents.tabular_q import TabularQAgent

    assert isinstance(agent, TabularQAgent)

    def policy(obs: np.ndarray, action_mask: np.ndarray) -> int:
        # 评估时用 obs 重建键：env 的 board_state 不在此接口，
        # 用相对平面 0/1 反推不够稳健；改为在 evaluate 脚本里闭包捕获。
        # 这里提供通用路径：将 obs 二值化为键。
        state = tuple(int(x > 0.5) for x in obs.ravel())
        # 注意：表格训练用的是 grid 的 (PLAYER/OPPONENT/EMPTY) 键，
        # 与 flat obs 键不一致。评估时应使用 make_tabular_policy_from_env。
        return agent.select_action(state, action_mask, explore=explore)

    return policy


def make_tabular_env_policy(agent) -> Callable[[GomokuEnv], PolicyFn]:
    """返回一个依赖 env 内部 board 的策略工厂（推荐用于表格 Q 评估）。"""

    def factory(env: GomokuEnv) -> PolicyFn:
        def policy(obs: np.ndarray, action_mask: np.ndarray) -> int:
            state = env.board.state_key()
            return agent.select_action(state, action_mask, explore=False)

        return policy

    return factory
