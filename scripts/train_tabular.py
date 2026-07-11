"""轨 A：训练表格 Q-learning（TD / Q-learning）。

用法:
  uv run python scripts/train_tabular.py
  uv run python scripts/train_tabular.py --episodes 30000 --config configs/board_3x3.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 保证以脚本方式运行时能找到包（uv run 下 editable 安装通常已足够）
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rl_lab.agents.tabular_q import TabularQAgent, train_tabular
from rl_lab.envs.gomoku_env import GomokuEnv
from rl_lab.game.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="训练表格 Q-learning")
    parser.add_argument("--config", type=str, default="configs/board_3x3.yaml")
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=None, help="默认读 config")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="models/tabular_q_3x3.pkl")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config if not Path(args.config).is_absolute() else args.config)
    gamma = args.gamma if args.gamma is not None else cfg.gamma

    env = GomokuEnv(board_size=cfg.board_size, win_length=cfg.win_length)
    agent = TabularQAgent(
        n_actions=cfg.n_actions,
        alpha=args.alpha,
        gamma=gamma,
        seed=args.seed,
    )

    print(
        f"开始表格 Q 训练: N={cfg.board_size}, K={cfg.win_length}, "
        f"episodes={args.episodes}, γ={gamma}"
    )
    train_tabular(env, agent, n_episodes=args.episodes)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    agent.save(out)
    print(f"模型已保存: {out}")


if __name__ == "__main__":
    main()
