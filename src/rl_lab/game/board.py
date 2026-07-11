"""可配置规模的连珠棋盘（无 RL，纯规则）。

课程对照：
- 本文件定义「环境底层动力学」中的棋盘状态转移与终局判定；
- N、K 参数化，Lab 用 N=K=3，扩展可用 N=11、K=5。

棋子编码（相对视角由 Env 再映射）：
  EMPTY=0, PLAYER=1, OPPONENT=-1
"""

from __future__ import annotations

import numpy as np

EMPTY = 0
PLAYER = 1
OPPONENT = -1


class Board:
    """N×N 棋盘，连 K 子胜。"""

    def __init__(self, board_size: int = 3, win_length: int = 3) -> None:
        self.board_size = board_size
        self.win_length = win_length
        self.n_actions = board_size * board_size
        # 内部用 int8 二维数组存储
        self.grid = np.zeros((board_size, board_size), dtype=np.int8)

    def copy(self) -> Board:
        other = Board(self.board_size, self.win_length)
        other.grid = self.grid.copy()
        return other

    def reset(self) -> None:
        self.grid.fill(EMPTY)

    def action_to_rc(self, action: int) -> tuple[int, int]:
        """动作 a ∈ {0,...,N²-1} → (row, col)，行优先。"""
        return divmod(int(action), self.board_size)

    def rc_to_action(self, row: int, col: int) -> int:
        return int(row * self.board_size + col)

    def is_legal(self, action: int) -> bool:
        if action < 0 or action >= self.n_actions:
            return False
        r, c = self.action_to_rc(action)
        return bool(self.grid[r, c] == EMPTY)

    def legal_actions(self) -> list[int]:
        return [a for a in range(self.n_actions) if self.is_legal(a)]

    def action_mask(self) -> np.ndarray:
        """长度 N² 的 0/1 mask，供策略过滤非法动作（对齐 PettingZoo 思想）。"""
        mask = np.zeros(self.n_actions, dtype=np.int8)
        for a in self.legal_actions():
            mask[a] = 1
        return mask

    def place(self, action: int, player: int) -> None:
        """在 action 处落子；调用方须先 is_legal。"""
        r, c = self.action_to_rc(action)
        self.grid[r, c] = np.int8(player)

    def is_full(self) -> bool:
        return bool(np.all(self.grid != EMPTY))

    def winner(self) -> int | None:
        """若某方已连 K 子返回其棋子值，否则 None。"""
        for player in (PLAYER, OPPONENT):
            if self._has_k_in_row(player):
                return player
        return None

    def _has_k_in_row(self, player: int) -> bool:
        """检查 player 是否存在任意方向连续 win_length 子。"""
        n, k = self.board_size, self.win_length
        g = self.grid
        # 四个方向：右、下、右下、左下
        directions = ((0, 1), (1, 0), (1, 1), (1, -1))
        for r in range(n):
            for c in range(n):
                if g[r, c] != player:
                    continue
                for dr, dc in directions:
                    if self._count_dir(r, c, dr, dc, player) >= k:
                        return True
        return False

    def _count_dir(self, r: int, c: int, dr: int, dc: int, player: int) -> int:
        n, k = self.board_size, self.win_length
        cnt = 0
        rr, cc = r, c
        while 0 <= rr < n and 0 <= cc < n and self.grid[rr, cc] == player:
            cnt += 1
            if cnt >= k:
                return cnt
            rr += dr
            cc += dc
        return cnt

    def state_key(self) -> tuple[int, ...]:
        """可哈希状态键：扁平元组，供表格 Q 做字典键。"""
        return tuple(int(x) for x in self.grid.ravel())

    def as_relative_planes(self, perspective: int = PLAYER) -> np.ndarray:
        """相对视角双平面观测，形状 (2, N, N)，取值 0/1。

        通道 0 = 当前视角方棋子；通道 1 = 对方棋子。
        与 PettingZoo tic-tac-toe 的「自我 / 对手」平面思想一致，
        便于日后 self-play（双方共用同一套网络）。
        """
        # 棋盘上对手棋子值为 -perspective（PLAYER=1, OPPONENT=-1）
        mine = (self.grid == perspective).astype(np.float32)
        theirs = (self.grid == -perspective).astype(np.float32)
        return np.stack([mine, theirs], axis=0)

    def as_flat_obs(self, perspective: int = PLAYER) -> np.ndarray:
        """SB3 MlpPolicy 友好的一维观测，形状 (2*N*N,)。"""
        return self.as_relative_planes(perspective).ravel()

    def render_lines(self, marks: dict[int, str] | None = None) -> list[str]:
        """生成文本棋盘行（供 CLI / 日志）。"""
        if marks is None:
            marks = {EMPTY: ".", PLAYER: "X", OPPONENT: "O"}
        n = self.board_size
        lines: list[str] = []
        # 列号
        header = "   " + " ".join(f"{c:2d}" for c in range(n))
        lines.append(header)
        for r in range(n):
            cells = " ".join(f"{marks[int(self.grid[r, c])]:2s}" for c in range(n))
            lines.append(f"{r:2d} {cells}")
        return lines
