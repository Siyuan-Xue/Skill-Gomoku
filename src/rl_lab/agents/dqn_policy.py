"""从 SB3 DQN 模型读取 Q 值并做 mask 选动作。

集中处理 SB3 API，避免各脚本重复。
"""

from __future__ import annotations

import numpy as np
import torch as th

from rl_lab.agents.masks import masked_argmax


def dqn_masked_action(model, obs: np.ndarray, action_mask: np.ndarray) -> int:
    """对观测计算 Q，在合法动作上 argmax。"""
    obs_b = np.asarray(obs, dtype=np.float32).reshape(1, -1)
    obs_tensor, _ = model.policy.obs_to_tensor(obs_b)
    with th.no_grad():
        q = model.policy.q_net(obs_tensor)
    q_np = q.detach().cpu().numpy().ravel()
    return masked_argmax(q_np, action_mask)
