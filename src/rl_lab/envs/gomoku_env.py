"""Gymnasium 单智能体环境：学习方 vs 随机对手。

课程对照（MDP 五元组）：
- S 状态：相对视角双平面 / 扁平向量
- A 动作：Discrete(N²)，落子位置
- P 转移：我方落子 + 对手随机落子（随机性来自对手）
- R 奖励：胜 +1 / 负或非法 -1 / 平或中间步 0（稀疏）
- γ 折扣：训练算法侧配置；本 env 逐步给即时奖励 r

非法落子：立即 reward=-1 并 terminated（PettingZoo tic-tac-toe 惯例）。
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_lab.envs.opponents import random_legal_action
from rl_lab.game.board import EMPTY, OPPONENT, PLAYER, Board
from rl_lab.game.config import BoardConfig


class GomokuEnv(gym.Env):
    """可配置 N、K 的连珠环境；默认 3×3 三子连珠。"""

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        board_size: int = 3,
        win_length: int = 3,
        render_mode: str | None = None,
        opponent: str = "random",
    ) -> None:
        super().__init__()
        self.cfg = BoardConfig(board_size=board_size, win_length=win_length)
        self.board = Board(board_size, win_length)
        self.render_mode = render_mode
        self.opponent_name = opponent
        self._rng = np.random.default_rng()

        # 动作：每个格子一个离散编号
        self.action_space = spaces.Discrete(self.cfg.n_actions)
        # 观测：扁平 (2*N*N,)，float32，值域 [0,1]
        # 选用扁平便于 SB3 MlpPolicy；scaling 到大棋盘可改为 (2,N,N)+CnnPolicy
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(self.cfg.obs_flat_dim,),
            dtype=np.float32,
        )

    def seed(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.board.reset()
        obs = self.board.as_flat_obs(PLAYER)
        return obs, self._info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """执行一步：我方 →（可选）对手 → 返回五元组。

        返回：(obs, reward, terminated, truncated, info)
        Gymnasium 将「任务结束」拆为 terminated（到达终止态）与 truncated（截断）。
        本游戏无时间上限截断，truncated 恒为 False。
        """
        action = int(action)

        # 1) 非法动作：惩罚并终局（便于 DQN 探索时学到「不能乱下」）
        if not self.board.is_legal(action):
            obs = self.board.as_flat_obs(PLAYER)
            return obs, -1.0, True, False, {**self._info(), "illegal": True}

        # 2) 我方落子
        self.board.place(action, PLAYER)
        w = self.board.winner()
        if w == PLAYER:
            return self.board.as_flat_obs(PLAYER), 1.0, True, False, self._info()
        if self.board.is_full():
            return self.board.as_flat_obs(PLAYER), 0.0, True, False, self._info()

        # 3) 对手落子（环境随机性）
        opp_action = self._opponent_move()
        if opp_action is not None:
            self.board.place(opp_action, OPPONENT)
            w = self.board.winner()
            if w == OPPONENT:
                return self.board.as_flat_obs(PLAYER), -1.0, True, False, self._info()
            if self.board.is_full():
                return self.board.as_flat_obs(PLAYER), 0.0, True, False, self._info()

        # 4) 对局继续，中间步奖励 0（稀疏奖励，最清晰）
        return self.board.as_flat_obs(PLAYER), 0.0, False, False, self._info()

    def _opponent_move(self) -> int | None:
        if self.opponent_name == "random":
            return random_legal_action(self.board, self._rng)
        raise ValueError(f"未知对手类型: {self.opponent_name}")

    def _info(self) -> dict[str, Any]:
        return {
            "action_mask": self.board.action_mask(),
            "board_state": self.board.state_key(),
        }

    def render(self) -> str | None:
        if self.render_mode == "ansi":
            return "\n".join(self.board.render_lines())
        return None
