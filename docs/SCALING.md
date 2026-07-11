# 从 3×3 扩到 11×11 五子棋

本 lab 默认 `board_size=3, win_length=3`。代码路径已参数化；放大棋盘时按下列清单推进。

## 1. 配置

```yaml
# configs/board_11x11.yaml
board_size: 11
win_length: 5
gamma: 0.99
```

```powershell
uv run python scripts/train_dqn.py --config configs/board_11x11.yaml --timesteps 500000 --out models/dqn_11x11
```

表格 Q：`train_tabular.py` 虽可改 config，但状态空间约 \(3^{121}\) 量级不可行，**不要**指望表格法。

## 2. 观测与策略网络

| 现状 (3×3) | 建议 (11×11) |
|------------|----------------|
| 扁平 `(2*N*N,)` + `MlpPolicy` | 保持 `(2,N,N)` 张量 + **CnnPolicy** 或自定义 CNN |
| 动作 9 | 动作 121，探索更难 |

改法思路：

1. `GomokuEnv.observation_space` 改为 `Box(shape=(2,N,N))`  
2. SB3：`DQN("CnnPolicy", ...)`（注意 SB3 对图像通道约定，可能需 `(C,H,W)` 与 dtype 调整）  
3. 或继续扁平但加宽网络（弱于 CNN 抓局部连子模式）

## 3. 非法动作

动作空间变大后，随机探索撞非法的比例上升。可选：

- 保持非法 -1 终局（简单，样本浪费）  
- 自定义策略包装：采样前 mask（更干净，实现稍多）  
- 换支持 mask 的算法（如 sb3-contrib MaskablePPO）——**超出今日 DQN 课程**，仅作了解

## 4. 对手与数据

随机对手在 11×11 上过弱，策略易「刷弱敌」饱和：

- 自对弈（self-play）历史模型  
- 简单启发式（冲四 / 活三）作对手  
- 课程学习：先小棋盘再微调到大棋盘  

## 5. 算力与超参

- 增大 `buffer_size`、`timesteps`  
- 降低学习率、加长探索  
- 有 GPU 时 PyTorch 自动可用；uv 已装 `torch`  

## 6. 代码改动检查清单

- [ ] 所有逻辑无硬编码 `3`（动作维、循环、观测维均来自 config）  
- [ ] `Board._has_k_in_row` 已按任意 K 实现（当前已支持）  
- [ ] 训练脚本接收 `--config`  
- [ ] train / play 使用同一 config
- [ ] 模型文件名与 N、K 对应，避免 3×3 权重误载 11×11  

## 7. 明确不做（除非另开课题）

- AlphaZero / MCTS  
- 大规模分布式 RLlib  
- 在线服务化对弈  

这些与「今日 DQN + 表格 Q 教学」目标分离。
