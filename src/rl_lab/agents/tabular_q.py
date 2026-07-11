"""表格 Q-learning（轨 A）。

课程对照：
- 价值函数 Q(s,a)：用字典（哈希表）精确存储，而非神经网络
- TD 目标：r + γ max_a' Q(s', a')   （终止态无 bootstrap）
- 更新：Q(s,a) ← Q(s,a) + α [TD目标 - Q(s,a)]
- 策略：ε-greedy（见 masks.masked_epsilon_greedy）

对 3×3 状态空间极小，表格完全可行；11×11 必须换函数近似（DQN）。
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict

import numpy as np

from rl_lab.agents.masks import masked_argmax, masked_epsilon_greedy
from rl_lab.envs.gomoku_env import GomokuEnv


class TabularQAgent:
    """表格型 Q 智能体。"""

    def __init__(
        self,
        n_actions: int,
        alpha: float = 0.3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
        seed: int | None = 42,
    ) -> None:
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        # Q 表：state_key → shape (n_actions,) 的数组；未见过的状态默认全 0
        self.q: DefaultDict[tuple[int, ...], np.ndarray] = defaultdict(
            lambda: np.zeros(n_actions, dtype=np.float64)
        )

    def _state_key(self, info: dict, obs: np.ndarray) -> tuple[int, ...]:
        # 优先用 env 提供的棋盘键（比 float obs 更稳）
        if "board_state" in info:
            return tuple(info["board_state"])
        # 回退：将观测量化为 0/1 元组
        return tuple(int(x > 0.5) for x in obs.ravel())

    def get_q(self, state: tuple[int, ...]) -> np.ndarray:
        return self.q[state]

    def select_action(
        self,
        state: tuple[int, ...],
        action_mask: np.ndarray,
        explore: bool = True,
    ) -> int:
        q_values = self.get_q(state)
        if explore:
            return masked_epsilon_greedy(q_values, action_mask, self.epsilon, self.rng)
        return masked_argmax(q_values, action_mask)

    def update(
        self,
        state: tuple[int, ...],
        action: int,
        reward: float,
        next_state: tuple[int, ...],
        next_mask: np.ndarray,
        terminated: bool,
    ) -> float:
        """一次 TD(0) Q-learning 更新，返回 TD error 便于日志。

        公式（与教科书一致）：
          δ = r + γ * max_a' Q(s',a') * (1-done)  -  Q(s,a)
          Q(s,a) ← Q(s,a) + α * δ
        其中 done=terminated 时 bootstrap 项为 0（终局无下一状态价值）。
        """
        q_sa = self.q[state][action]
        if terminated:
            td_target = reward
        else:
            next_q = self.get_q(next_state).copy()
            mask = np.asarray(next_mask).astype(bool)
            if mask.any():
                next_q[~mask] = -np.inf
                best_next = float(np.max(next_q))
                if not np.isfinite(best_next):
                    best_next = 0.0
            else:
                best_next = 0.0
            td_target = reward + self.gamma * best_next
        td_error = td_target - q_sa
        self.q[state][action] = q_sa + self.alpha * td_error
        return float(td_error)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_actions": self.n_actions,
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "q": dict(self.q),
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, path: str | Path) -> TabularQAgent:
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        agent = cls(
            n_actions=payload["n_actions"],
            alpha=payload["alpha"],
            gamma=payload["gamma"],
            epsilon=payload["epsilon"],
            epsilon_min=payload["epsilon_min"],
            epsilon_decay=payload["epsilon_decay"],
        )
        for k, v in payload["q"].items():
            agent.q[k] = np.asarray(v, dtype=np.float64)
        return agent


def train_tabular(
    env: GomokuEnv,
    agent: TabularQAgent,
    n_episodes: int = 20000,
    log_every: int = 2000,
) -> list[float]:
    """在 env 上训练表格 Q，返回每局回报列表。"""
    returns: list[float] = []
    for ep in range(1, n_episodes + 1):
        obs, info = env.reset()
        state = agent._state_key(info, obs)
        done = False
        ep_ret = 0.0
        while not done:
            mask = info["action_mask"]
            action = agent.select_action(state, mask, explore=True)
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            done = terminated or truncated
            next_state = agent._state_key(next_info, next_obs)
            agent.update(
                state,
                action,
                float(reward),
                next_state,
                next_info["action_mask"],
                terminated,
            )
            ep_ret += float(reward)
            state = next_state
            info = next_info
            obs = next_obs
        agent.decay_epsilon()
        returns.append(ep_ret)
        if ep % log_every == 0:
            avg = float(np.mean(returns[-log_every:]))
            print(
                f"[tabular] episode={ep}/{n_episodes} "
                f"avg_return@{log_every}={avg:.3f} eps={agent.epsilon:.3f} "
                f"|Q|={len(agent.q)}"
            )
    return returns
