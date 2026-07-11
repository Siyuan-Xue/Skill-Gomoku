# rl-lab：3×3 三子连珠强化学习实验

教学向小 lab：在可配置棋盘上学习 **表格 Q-learning** 与 **DQN**，对照课程中的 MDP、回报、价值函数、TD、神经网络近似 Q。

**主线是训练**；终端人机 `play.py` 仅作验模型。目标是理解算法映射，不是做出强力五子棋产品。

## 技术栈（调研结论摘要）

| 层级 | 选型 | 说明 |
|------|------|------|
| 语言 | Python 3.11+ | RL 生态标准 |
| 环境 API | [Gymnasium](https://gymnasium.farama.org/) | 单智能体 `reset/step` ↔ MDP |
| 算法库 | [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) DQN | 不手写 replay / target net |
| 后端 | PyTorch（经 SB3） | 与「神经网络 / 反向传播」一致 |
| 表格 Q | NumPy | 教科书级 TD 更新，状态可哈希 |
| 工程 | [uv](https://github.com/astral-sh/uv) | `uv init` / `uv add` / `uv run` |

多人对局库 [PettingZoo](https://pettingzoo.farama.org/) 的 tic-tac-toe 观测设计（双平面 + action mask）被本 lab **借鉴**，但因不可配置 11×11，棋盘与 Env 自建。

更完整的概念对照见 [`docs/LEARNING.md`](docs/LEARNING.md)；扩展路线见 [`docs/SCALING.md`](docs/SCALING.md)。

## 安装

需已安装 [uv](https://docs.astral.sh/uv/)。

```powershell
cd rl-lab
uv sync
```

## 快速开始（主线）

```powershell
# 轨 A：表格 Q-learning（CPU 约数十秒～一两分钟）
uv run python scripts/train_tabular.py

# 轨 B：SB3 DQN（约数分钟，视 CPU 而定）
uv run python scripts/train_dqn.py
```

训练过程中可看日志：表格 Q 的 `avg_return`；DQN 的 `ep_rew_mean` / `loss`（均为训练过程指标，非单独评估模块）。

可选 TensorBoard：

```powershell
uv run python scripts/train_dqn.py --tensorboard runs/dqn
uv run tensorboard --logdir runs/dqn
```

## 人机（次线，最简终端）

```powershell
uv run python scripts/play.py --agent tabular --model models/tabular_q_3x3.pkl
uv run python scripts/play.py --agent dqn --model models/dqn_3x3.zip
```

输入动作编号 `0..8`（3×3 行优先）或 `行 列`，`q` 退出。

## 目录

```text
configs/           # board_size / win_length（3×3 与 11×11 占位）
docs/              # LEARNING（教材对照）、SCALING
scripts/           # train_tabular / train_dqn / play
src/rl_lab/
  game/            # 棋盘规则（无 RL）
  envs/            # Gymnasium 环境 + 随机对手
  agents/          # 表格 Q、mask、DQN 推理辅助
  utils/           # 文本棋盘
models/            # 训练产出
```

## 问题设定（教学简化）

- 学习方为「当前先手视角」；对手为 **随机合法落子**（随机性并入转移 P）
- 奖励：胜 `+1` / 负或非法 `-1` / 平或中间步 `0`
- 非法落子在训练中立即终局惩罚；对弈时用 **action mask** 过滤

对随机对手训练回报上升 **不等于** 强棋力，只说明在该 MDP 下 TD/DQN 在学习。

## 扩展到 11×11

改 `configs/board_11x11.yaml`（`board_size: 11`, `win_length: 5`），见 `docs/SCALING.md`。表格 Q 将不可行，需 DQN + 更强对手 / 更长训练。
