"""【插槽 2 · Mock 占位实现】SMPL <-> HumanML3D 格式桥接适配器。

后续接入真实模型时：
- 在 normalize_to_humanml3d 中调用 HumanML3D 的 process_file / extract_features，
  输出标准 (T, 263) 特征张量，直接喂给 SMooDi / LoRA-MDM / DNO / SALAD。
- 在 features_to_joints 中调用 recover_from_ric(features, joints_num=22) 还原三维坐标。
"""

from __future__ import annotations

import numpy as np

from backend.adapters.base import BaseFormatConverter
from backend.schemas import MotionSequence


class MockFormatConverter(BaseFormatConverter):
    name = "mock_format_converter"
    mode = "mock"
    paper_ref = "预留给 HumanML3D (CVPR 2022) 263维标准动作表示脚本"
    description = "执行真实帧率线性重采样（如 60fps -> 20fps），预留 263 维特征打包/解包接口"

    def normalize_to_humanml3d(
        self, motion: MotionSequence, target_fps: int = 20
    ) -> MotionSequence:
        joints = motion.joint_positions
        if motion.fps != target_fps and motion.num_frames > 1:
            duration = (motion.num_frames - 1) / max(motion.fps, 1)
            new_frames = max(2, int(round(duration * target_fps)) + 1)
            src_t = np.linspace(0.0, duration, motion.num_frames)
            dst_t = np.linspace(0.0, duration, new_frames)
            resampled = np.zeros((new_frames, joints.shape[1], 3), dtype=np.float64)
            for j in range(joints.shape[1]):
                for c in range(3):
                    resampled[:, j, c] = np.interp(dst_t, src_t, joints[:, j, c])
            joints = resampled

        # 占位 263 维特征（仅保持张量形状约定，前 66 维填入扁平关节坐标）
        feats = np.zeros((joints.shape[0], 263), dtype=np.float32)
        feats[:, :66] = joints.reshape(joints.shape[0], 66).astype(np.float32)

        return MotionSequence(
            fps=target_fps,
            joint_positions=joints,
            smpl_poses=motion.smpl_poses,
            humanml3d_features=feats,
            metadata={**motion.metadata, "normalized_fps": target_fps, "format": "HumanML3D-22J-mock"},
        )

    def features_to_joints(
        self, features: np.ndarray, fps: int = 20
    ) -> MotionSequence:
        joints = features[:, :66].reshape(-1, 22, 3).astype(np.float64)
        return MotionSequence(
            fps=fps,
            joint_positions=joints,
            humanml3d_features=features,
            metadata={"recovered_by": self.name},
        )
