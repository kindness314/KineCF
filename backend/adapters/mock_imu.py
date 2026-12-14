"""【插槽 1 · Mock 占位实现】稀疏 6-IMU 三维人体姿态重建适配器。

后续接入真实模型（PIP / PNP / GlobalPose / TransPose）时的替换方式：
1. 新建 backend/adapters/pip_imu.py，继承 BaseIMUReconstructor；
2. 在 __init__ 中加载 PIP/PNP 预训练权重；
3. 在 reconstruct(imu_seq) 中调用真实推理，返回 (T, 22, 3) 的 MotionSequence；
4. 在 backend/registry.py 中将 imu_reconstructor 指向新类即可。
"""

from __future__ import annotations

import numpy as np

from backend.adapters.base import BaseIMUReconstructor
from backend.adapters.kinematics import synthesize_motion
from backend.schemas import IMUSequence, MotionSequence


class MockIMUReconstructor(BaseIMUReconstructor):
    name = "mock_imu_reconstructor"
    mode = "mock"
    paper_ref = "预留给 PIP (CVPR 2022) / PNP (SIGGRAPH 2024) / GlobalPose (SIGGRAPH 2025)"
    description = "从 6 颗 IMU 加速度/姿态统计特征估计步频、前倾角与摆臂幅度，生成占位 22 关节序列"

    def reconstruct(self, imu_seq: IMUSequence) -> MotionSequence:
        traits = self._estimate_traits_from_imu(imu_seq)
        duration = 3.2
        if imu_seq.acceleration is not None and imu_seq.acceleration.shape[0] > 10:
            duration = float(np.clip(imu_seq.acceleration.shape[0] / max(imu_seq.fps, 1), 2.0, 6.0))

        joints, _, _ = synthesize_motion(
            prompt="walk forward",
            traits=traits,
            duration_sec=duration,
            fps=imu_seq.fps,
            seed=101,
        )

        return MotionSequence(
            fps=imu_seq.fps,
            joint_positions=joints,
            smpl_poses=None,
            humanml3d_features=None,
            metadata={
                "source_name": imu_seq.source_name,
                "estimated_traits": traits,
                "reconstructor": self.name,
            },
        )

    @staticmethod
    def _estimate_traits_from_imu(imu_seq: IMUSequence) -> dict:
        """从原始 IMU 数值中提取粗略步态参数（保证上传不同 CSV 时有真实响应变化）。"""
        traits = {
            "cadence": 1.05,
            "stride_scale": 1.0,
            "torso_lean": 0.08,
            "arm_swing": 0.58,
            "lateral_sway": 0.032,
            "shoulder_hunch": 0.0,
        }
        if imu_seq.acceleration is not None and imu_seq.acceleration.size >= 18:
            acc = imu_seq.acceleration  # (T, 6, 3)
            # 利用脚踝加速度能量估计步频与步幅
            ankle_energy = float(np.std(acc[:, 4:6, :]))
            wrist_energy = float(np.std(acc[:, 2:4, :]))
            pelvis_z_mean = float(np.mean(acc[:, 0, 2]))

            traits["cadence"] = round(float(np.clip(0.75 + ankle_energy * 0.14, 0.72, 1.45)), 3)
            traits["stride_scale"] = round(float(np.clip(0.82 + ankle_energy * 0.09, 0.80, 1.30)), 3)
            traits["arm_swing"] = round(float(np.clip(0.32 + wrist_energy * 0.16, 0.30, 1.05)), 3)
            traits["torso_lean"] = round(float(np.clip(0.05 + abs(pelvis_z_mean) * 0.06, 0.0, 0.32)), 3)
            traits["lateral_sway"] = round(float(np.clip(0.024 + float(np.std(acc[:, 0, 0])) * 0.015, 0.02, 0.07)), 4)

        if imu_seq.metadata:
            for k in traits:
                if k in imu_seq.metadata:
                    traits[k] = float(imu_seq.metadata[k])
        return traits
