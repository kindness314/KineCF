"""【插槽 1 接入模板】基于 PIP / PNP / GlobalPose 的稀疏 6-IMU 三维姿态重建。

使用步骤（负责 IMU 重建的队友）：
1. 复制本文件为 `backend/adapters/pip_imu.py`；
2. 将官方仓库代码（github.com/Xinyu-Yi/PIP 或 PNP）放到 `third_party/pip/`，
   并将预训练权重放到 `weights/pip/`（已在 .gitignore 忽略）；
3. 补全下方的 `_load_model()` 与 `reconstruct()`；
4. 在 `backend/registry.py` 的 `IMU_ADAPTERS` 中登记 `"pip": PIPIMUReconstructor`；
5. 运行 `$env:IMU_ADAPTER_IMU="pip"; python app.py` 验证切换效果。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from backend.adapters.base import BaseIMUReconstructor
from backend.schemas import IMUSequence, MotionSequence


class PIPIMUReconstructor(BaseIMUReconstructor):
    name = "pip_sparse_imu"
    mode = "real"
    paper_ref = "PIP (CVPR 2022) / PNP (SIGGRAPH 2024)"
    description = "稀疏 6 颗 IMU 物理约束三维人体姿态与全局位移重建"

    def __init__(self, weights_dir: str = "weights/pip", device: str = "cuda") -> None:
        self.weights_dir = Path(weights_dir)
        self.device = device
        self.model = None
        # TODO: 按需在初始化时延迟加载或预加载权重
        # self._load_model()

    def _load_model(self) -> None:
        """TODO: 加载 PIP / PNP 神经网络权重与 SMPL 模型。"""
        raise NotImplementedError("请在此处加载 PIP/PNP 预训练权重与 SMPL 人体模型")

    def reconstruct(self, imu_seq: IMUSequence) -> MotionSequence:
        """输入 IMUSequence (T, 6, 3) 加速度与朝向，输出 (T, 22, 3) MotionSequence。"""
        if self.model is None:
            self._load_model()

        # TODO:
        # 1. 将 imu_seq.acceleration / imu_seq.orientation 转为 torch.Tensor
        # 2. 调用 PIP/PNP 推理得到 SMPL 轴角 pose (T, 72) 与全局根位移 tran (T, 3)
        # 3. 通过 SMPL 前向运动学得到 24 关节三维坐标 joints_24 (T, 24, 3)
        # 4. 切片取前 22 个核心关节 joints_22 = joints_24[:, :22, :]
        raise NotImplementedError("请补全 PIP/PNP 推理逻辑并返回 MotionSequence")
