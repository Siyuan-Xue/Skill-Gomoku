# 教科书概念 ↔ 代码对照

本文把「今日学习内容」锚到本仓库具体位置，便于对照教材阅读。

---

## 1. 机器学习基础

| 概念 | 在本 lab 中的位置 |
|------|-------------------|
| 线性模型 / 浅层函数 | 表格 Q 可看成「每个 (s,a) 一个参数」的极端查表模型 |
| 神经网络 | SB3 `DQN("MlpPolicy")`：`scripts/train_dqn.py` 中 `net_arch=[128,128]` |
| 梯度下降与反向传播 | **不手写**；由 PyTorch 在 SB3 的 `model.learn()` 内完成 |
| 损失函数（直觉） | DQN 拟合 TD 目标：使 \(Q_\theta(s,a) \approx r + \gamma \max_{a'} Q_{\theta^-}(s',a')\) |

扩展阅读（可选，非本仓库代码）：[CleanRL DQN](https://docs.cleanrl.dev/rl-algorithms/dqn/) 单文件实现，便于看清 replay / target 的每一行。

---

## 2. 蒙特卡洛方法

| 概念 | 位置 |
|------|------|
| 随机变量 | 对手随机落子 → `envs/opponents.py`；ε-greedy 探索 → `agents/masks.py` |
| 采样估计期望 | `utils/mc_eval.py`：\(\hat{V} \approx \frac{1}{N}\sum_i G_i\) |
| 与 TD 的区别 | MC **整局结束后**用回报平均做**评估**；Q-learning/DQN 用 **TD 目标逐步更新** |

运行：

```powershell
uv run python scripts/evaluate.py --agent tabular --model models/tabular_q_3x3.pkl --episodes 500
```

---

## 3. 强化学习基本概念

| 概念 | 位置 |
|------|------|
| **MDP** | `envs/gomoku_env.py`：`reset` / `step` 实现状态转移与奖励 |
| 状态 \(S\) | 棋盘；观测为相对视角扁平向量 `Board.as_flat_obs`（我方/对方双平面） |
| 动作 \(A\) | `Discrete(N²)`，编号 `r*N+c` |
| 转移 \(P\) | 我方落子 + 对手随机落子（`step` 内） |
| 奖励 \(R\) | 胜 +1 / 负或非法 -1 / 否则 0 |
| **策略** \(\pi\) | ε-greedy（表格）；DQN 的 ε-greedy 在 SB3 内；评估时 greedy+mask |
| **回报** \(G_t\) | 一局累计奖励；稀疏设定下常等于终局 \(r\) |
| **折扣回报** | \(\gamma\) 见 `configs/*.yaml` 与 agent/DQN 的 `gamma` |
| **价值函数** \(Q(s,a)\) | 表格：`TabularQAgent.q`；DQN：网络输出各动作的 Q |

非法动作：训练时惩罚终局；推理时 `action_mask` + `masked_argmax`。

---

## 4. TD、Q-learning、DQN

### 4.1 Q-learning（表格）— `agents/tabular_q.py`

更新公式（与教材一致）：

\[
Q(s,a) \leftarrow Q(s,a) + \alpha \big[ r + \gamma \max_{a'} Q(s',a') \cdot (1-\text{done}) - Q(s,a) \big]
\]

- `TabularQAgent.update`：实现上式  
- `train_tabular`：episode 循环 + ε 衰减  
- 入口：`scripts/train_tabular.py`

### 4.2 TD 思想

- **自举（bootstrap）**：用 \( \max_{a'} Q(s',a') \) 估计后续回报，而不等整局结束  
- 终局 `terminated=True` 时 **不** bootstrap  

### 4.3 DQN — `scripts/train_dqn.py` + Stable-Baselines3

| 教材组件 | 本 lab |
|----------|--------|
| \(Q_\theta(s,\cdot)\) 网络 | `MlpPolicy`，输入 `2*N*N` 维 |
| 经验回放 | SB3 `buffer_size` |
| 目标网络 \(Q_{\theta^-}\) | SB3 `target_update_interval` / `tau` |
| TD 训练 | `model.learn(total_timesteps=...)` |
| ε 探索 | `exploration_fraction` 等超参 |

推理时 mask：`agents/dqn_policy.py` 的 `dqn_masked_action`。

### 4.4 两轨对比

| | 表格 Q | DQN |
|--|--------|-----|
| \(Q\) 表示 | 字典表 | 神经网络 |
| 3×3 | 足够 | 可演示 |
| 11×11 | 状态爆炸，不可行 | 需 CNN + 更长训练 |
| 实现 | 自写数十行 TD（教学必需） | **库实现**（避免自造轮子） |

---

## 5. 建议阅读顺序

1. `game/board.py` — 规则与状态  
2. `envs/gomoku_env.py` — MDP  
3. `agents/tabular_q.py` — TD / Q-learning  
4. `utils/mc_eval.py` — 蒙特卡洛评估  
5. `scripts/train_dqn.py` — 函数近似 Q  
6. `docs/SCALING.md` — 如何放大棋盘  

---

## 6. 诚实边界

- 对手是随机的 → 学到的是「打随机」的策略，不是人类顶级棋力  
- 今日课程不覆盖 AlphaZero / MCTS / 自对弈主路径；见 SCALING 后续方向  
