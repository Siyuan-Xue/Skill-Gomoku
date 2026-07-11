"""轨 A：训练表格 Q-learning，并做一次蒙特卡洛评估。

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
from rl_lab.utils.mc_eval import mc_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="训练表格 Q-learning")
    parser.add_argument("--config", type=str, default="configs/board_3x3.yaml")
    parser.add_argument("--episodes", type=int, default=20000)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--gamma", type=float, default=None, help="默认读 config")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="models/tabular_q_3x3.pkl")
    parser.add_argument("--eval-episodes", type=int, default=500)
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

    # 评估时用 env.board 状态键（与训练一致）
    def policy(obs, action_mask):
        state = env.board.state_key()
        return agent.select_action(state, action_mask, explore=False)

    # 注意：mc_evaluate 每局 reset 后 board 正确；policy 闭包读 env.board 即可
    result = mc_evaluate(env, policy, n_episodes=args.eval_episodes, seed=0)
    print(
        f"[MC 评估] episodes={result.n_episodes} "
        f"win={result.win_rate:.1%} loss={result.loss_rate:.1%} "
        f"draw={result.draw_rate:.1%} mean_return={result.mean_return:.3f}"
    )
    print("说明：以上为对「随机对手」的蒙特卡洛采样估计，非 TD 学习过程。")


if __name__ == "__main__":
    main()
