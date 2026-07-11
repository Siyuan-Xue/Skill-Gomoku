"""棋盘与训练相关配置。

设计目标：board_size / win_length 一处修改即可切换 3×3 与 11×11，
避免在逻辑里写死常数 3（为 scaling 预留）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class BoardConfig:
    """对应 YAML 中的棋盘参数。"""

    board_size: int = 3
    win_length: int = 3
    gamma: float = 0.99

    def __post_init__(self) -> None:
        if self.board_size < 1:
            raise ValueError("board_size 必须 >= 1")
        if not (1 <= self.win_length <= self.board_size):
            raise ValueError("win_length 须满足 1 <= win_length <= board_size")

    @property
    def n_actions(self) -> int:
        """离散动作个数 = N²（每个格子一个落点）。"""
        return self.board_size * self.board_size

    @property
    def obs_flat_dim(self) -> int:
        """扁平观测维度：2 个通道 × N × N（我方 / 对方棋子平面）。"""
        return 2 * self.board_size * self.board_size


def load_config(path: str | Path | None = None) -> BoardConfig:
    """从 YAML 加载配置；path 为 None 时使用 3×3 默认值。"""
    if path is None:
        return BoardConfig()
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    return BoardConfig(
        board_size=int(raw.get("board_size", 3)),
        win_length=int(raw.get("win_length", 3)),
        gamma=float(raw.get("gamma", 0.99)),
    )


def default_config_path(name: str = "board_3x3.yaml") -> Path:
    """仓库根目录下 configs/ 的路径（相对脚本运行位置做查找）。"""
    here = Path(__file__).resolve()
    # src/rl_lab/game/config.py → 仓库根
    root = here.parents[3]
    return root / "configs" / name
