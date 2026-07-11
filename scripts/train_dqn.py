"""轨 B：用 Stable-Baselines3 的 DQN 训练（避免手写 replay / target net）。

课程对照：
- Q_θ(s,a)：神经网络近似动作价值（相对表格 Q 的「函数近似」）
- TD 目标 + 经验回放 + 目标网络：均在 SB3 内部实现
- 梯度下降 / 反向传播：PyTorch 在 SB3 训练循环中完成

用法:
  uv run python scripts/train_dqn.py
  uv run python scripts/train_dqn.py --timesteps 100000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

from rl_lab.agents.dqn_policy import dqn_masked_action
from rl_lab.envs.gomoku_env import GomokuEnv
from rl_lab.game.config import load_config
from rl_lab.utils.mc_eval import mc_evaluate


def make_env(board_size: int, win_length: int, seed: int) -> Monitor:
    env = GomokuEnv(board_size=board_size, win_length=win_length)
    env.reset(seed=seed)
    return Monitor(env)


def main() -> None:
    parser = argparse.ArgumentParser(description="SB3 DQN 训练")
    parser.add_argument("--config", type=str, default="configs/board_3x3.yaml")
    parser.add_argument("--timesteps", type=int, default=80000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="models/dqn_3x3")
    parser.add_argument("--eval-episodes", type=int, default=300)
    parser.add_argument("--tensorboard", type=str, default="", help="如 runs/dqn；空则关闭")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = load_config(cfg_path)

    env = make_env(cfg.board_size, cfg.win_length, args.seed)

    # 超参针对短 episode、小状态：较小 buffer 与较积极探索衰减
    tb = args.tensorboard or None
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=1e-3,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        tau=1.0,  # 硬更新目标网络（经典 DQN）
        gamma=cfg.gamma,
        train_freq=4,
        gradient_steps=1,
        target_update_interval=500,
        exploration_fraction=0.3,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05,
        verbose=1,
        seed=args.seed,
        tensorboard_log=tb,
        policy_kwargs=dict(net_arch=[128, 128]),
    )

    print(
        f"开始 DQN 训练: N={cfg.board_size}, K={cfg.win_length}, "
        f"timesteps={args.timesteps}, γ={cfg.gamma}"
    )
    model.learn(total_timesteps=args.timesteps, log_interval=50)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    print(f"模型已保存: {out}.zip")

    # 评估：对 Q 向量做 action mask，避免非法子
    eval_env = GomokuEnv(board_size=cfg.board_size, win_length=cfg.win_length)

    def policy(obs, action_mask):
        # SB3 DQN 不原生 action mask；推理时对 Q 做 masked argmax
        return dqn_masked_action(model, obs, action_mask)

    result = mc_evaluate(eval_env, policy, n_episodes=args.eval_episodes, seed=0)
    print(
        f"[MC 评估] episodes={result.n_episodes} "
        f"win={result.win_rate:.1%} loss={result.loss_rate:.1%} "
        f"draw={result.draw_rate:.1%} mean_return={result.mean_return:.3f}"
    )


if __name__ == "__main__":
    main()
