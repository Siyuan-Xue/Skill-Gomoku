"""主线：蒙特卡洛评估已训练策略（或随机基线）。

用法:
  uv run python scripts/evaluate.py --agent random
  uv run python scripts/evaluate.py --agent tabular --model models/tabular_q_3x3.pkl
  uv run python scripts/evaluate.py --agent dqn --model models/dqn_3x3.zip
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
from rl_lab.envs.gomoku_env import GomokuEnv
from rl_lab.game.config import load_config
from rl_lab.utils.mc_eval import mc_evaluate, random_policy_factory


def main() -> None:
    parser = argparse.ArgumentParser(description="蒙特卡洛评估")
    parser.add_argument("--agent", choices=["random", "tabular", "dqn"], required=True)
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--config", type=str, default="configs/board_3x3.yaml")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = load_config(cfg_path)
    env = GomokuEnv(board_size=cfg.board_size, win_length=cfg.win_length)

    if args.agent == "random":
        policy = random_policy_factory(np.random.default_rng(args.seed))
    elif args.agent == "tabular":
        if not args.model:
            raise SystemExit("tabular 需要 --model path/to/tabular_q_3x3.pkl")
        model_path = Path(args.model)
        if not model_path.is_absolute():
            model_path = ROOT / model_path
        agent = TabularQAgent.load(model_path)

        def policy(obs, action_mask):
            state = env.board.state_key()
            return agent.select_action(state, action_mask, explore=False)

    else:  # dqn
        if not args.model:
            raise SystemExit("dqn 需要 --model path/to/dqn_3x3.zip")
        from stable_baselines3 import DQN

        model_path = Path(args.model)
        if not model_path.is_absolute():
            model_path = ROOT / model_path
        # SB3 save 可能带或不带 .zip
        load_path = str(model_path)
        if load_path.endswith(".zip"):
            load_path = load_path[:-4]
        model = DQN.load(load_path)

        def policy(obs, action_mask):
            return dqn_masked_action(model, obs, action_mask)

    result = mc_evaluate(env, policy, n_episodes=args.episodes, seed=args.seed)
    print("=== 蒙特卡洛评估（采样平均，无 TD 更新）===")
    print(f"agent={args.agent} episodes={result.n_episodes}")
    print(
        f"win={result.win_rate:.1%}  loss={result.loss_rate:.1%}  "
        f"draw={result.draw_rate:.1%}"
    )
    print(f"mean_return={result.mean_return:.4f}")
    print(f"counts: W={result.wins} L={result.losses} D={result.draws}")


if __name__ == "__main__":
    main()
