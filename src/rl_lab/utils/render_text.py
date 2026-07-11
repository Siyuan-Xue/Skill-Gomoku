"""终端文本棋盘渲染（训练日志 / 最简人机共用）。"""

from __future__ import annotations

from rl_lab.game.board import Board


def print_board(board: Board) -> None:
    for line in board.render_lines():
        print(line)
