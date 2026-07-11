"""次线：最简终端人机，用于手感验证模型（非展示重点）。

用法:
  uv run python scripts/play.py --agent tabular --model models/tabular_q_3x3.pkl
  uv run python scripts/play.py --agent dqn --model models/dqn_3x3.zip
  uv run python scripts/play.py --agent random
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_lab.agents.dqn_policy import dqn_masked_action
from rl_lab.agents.tabular_q import TabularQAgent
from rl_lab.game.board import OPPONENT, PLAYER, Board
from rl_lab.game.config import load_config
from rl_lab.utils.render_text import print_board


def _perspective_board(board: Board, ai_piece: int) -> Board:
    """训练时学习方恒为 PLAYER。若 AI 执 O，需翻转棋盘再推理。"""
    if ai_piece == PLAYER:
        return board
    rel = board.copy()
    rel.grid = -rel.grid
    return rel


def load_ai(agent_name: str, model_path: str, ai_piece: int):
    if agent_name == "random":
        rng = np.random.default_rng()

        def act(board: Board) -> int:
            legal = board.legal_actions()
            return int(rng.choice(legal))

        return act

    if agent_name == "tabular":
        path = Path(model_path)
        if not path.is_absolute():
            path = ROOT / path
        agent = TabularQAgent.load(path)

        def act(board: Board) -> int:
            rel = _perspective_board(board, ai_piece)
            state = rel.state_key()
            return agent.select_action(state, board.action_mask(), explore=False)

        return act

    if agent_name == "dqn":
        from stable_baselines3 import DQN

        path = Path(model_path)
        if not path.is_absolute():
            path = ROOT / path
        load_path = str(path)
        if load_path.endswith(".zip"):
            load_path = load_path[:-4]
        model = DQN.load(load_path)

        def act(board: Board) -> int:
            rel = _perspective_board(board, ai_piece)
            obs = rel.as_flat_obs(PLAYER)
            return dqn_masked_action(model, obs, board.action_mask())

        return act

    raise ValueError(agent_name)


def main() -> None:
    parser = argparse.ArgumentParser(description="最简人机对弈")
    parser.add_argument("--agent", choices=["random", "tabular", "dqn"], default="random")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--config", type=str, default="configs/board_3x3.yaml")
    parser.add_argument("--ai-first", action="store_true", help="AI 先手（默认人类先手）")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = load_config(cfg_path)
    board = Board(cfg.board_size, cfg.win_length)

    human_is_x = not args.ai_first
    ai_piece = OPPONENT if human_is_x else PLAYER
    ai_act = load_ai(args.agent, args.model, ai_piece)

    print(f"N={cfg.board_size} K={cfg.win_length} | 你={'X' if human_is_x else 'O'} AI={args.agent}")
    print(f"输入动作编号 0..{cfg.n_actions - 1}（行优先），或 r c。q 退出。")
    print_board(board)

    human_turn = human_is_x

    while True:
        w = board.winner()
        if w is not None:
            if (w == PLAYER and human_is_x) or (w == OPPONENT and not human_is_x):
                print("你赢了。")
            else:
                print("AI 赢了。")
            break
        if board.is_full():
            print("平局。")
            break

        if human_turn:
            raw = input("你的落子> ").strip().lower()
            if raw in {"q", "quit", "exit"}:
                print("退出。")
                return
            try:
                parts = raw.replace(",", " ").split()
                if len(parts) == 1:
                    action = int(parts[0])
                elif len(parts) == 2:
                    action = board.rc_to_action(int(parts[0]), int(parts[1]))
                else:
                    raise ValueError
            except ValueError:
                print("输入无效，请重试。")
                continue
            if not board.is_legal(action):
                print("非法位置，请重试。")
                continue
            piece = PLAYER if human_is_x else OPPONENT
            board.place(action, piece)
        else:
            action = ai_act(board)
            print(f"AI 落子: {action} -> {board.action_to_rc(action)}")
            board.place(action, ai_piece)

        print_board(board)
        human_turn = not human_turn


if __name__ == "__main__":
    main()
