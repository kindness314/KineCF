"""【插槽 2 · 真实数学实现】SMPL <-> HumanML3D (22 关节 / 263 维) 标准格式桥接器。

严格遵循 HumanML3D (Chuan Guo et al., CVPR 2022) 263 维通道布局：
- [0]       : 根节点绕 Y 轴角速度 (1)
- [1:3]     : 根节点局部 XZ 线速度 (2)
- [3]       : 根节点高度 Y (1)
- [4:67]    : 21 个非根关节点的根不变局部三维坐标 RIC (63)
- [67:193]  : 21 段骨骼连续 6D 旋转表征 (126)
- [193:259] : 22 个关节点的局部帧间速度 (66)
- [259:263] : 双脚 4 接触点标记 [left_ankle, left_foot, right_ankle, right_foot] (4)
总计：1 + 2 + 1 + 63 + 126 + 66 + 4 = 263 维。

支持：
1. 任意帧率 SMPL 24/22 关节 -> 20fps HumanML3D 263 维标准特征提取；
2. 任意模型输出的 (T, 263) 特征 -> (T, 22, 3) 三维关节点精确还原 (recover_from_ric)；
3. 直接加载外部 .npy / .npz 真实开源动捕数据文件（支持 HumanML3D 263 维与 22/24 关节坐标）。
"""

from __future__ import annotations

import io
from typing import Tuple
import numpy as np

from backend.adapters.base import BaseFormatConverter
from backend.schemas import MotionSequence, SKELETON_EDGES

# 双脚接触检测关节索引：left_ankle(7), left_foot(10), right_ankle(8), right_foot(11)
FOOT_CONTACT_JOINTS = [7, 10, 8, 11]

# 每个非根关节 1..21 对应的父节点索引（由 SKELETON_EDGES 导出）
_PARENT_MAP = {child: parent for parent, child in SKELETON_EDGES}


def _rot_y_batch(vecs: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """绕 Y 轴批量旋转三维向量。vecs: (..., 3), angles: (...) -> (..., 3)。"""
    c = np.cos(angles)
    s = np.sin(angles)
    x = vecs[..., 0]
    y = vecs[..., 1]
    z = vecs[..., 2]
    out = np.empty_like(vecs, dtype=np.float64)
    out[..., 0] = c * x + s * z
    out[..., 1] = y
    out[..., 2] = -s * x + c * z
    return out


def _rot_y_2d(xz: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """绕 Y 轴批量旋转二维 (x, z) 向量。xz: (..., 2), angles: (...) -> (..., 2)。"""
    c = np.cos(angles)
    s = np.sin(angles)
    x = xz[..., 0]
    z = xz[..., 1]
    out = np.empty_like(xz, dtype=np.float64)
    out[..., 0] = c * x + s * z
    out[..., 1] = -s * x + c * z
    return out


def _estimate_root_yaw(joints: np.ndarray) -> np.ndarray:
    """根据左右髋与左右肩连线估计每帧人体面朝方向角 yaw（+Z 为 0 弧度）。"""
    across_hip = joints[:, 1] - joints[:, 2]       # left_hip - right_hip
    across_sh = joints[:, 16] - joints[:, 17]      # left_shoulder - right_shoulder
    across = across_hip + across_sh
    # 右手系 Y 朝上：forward = across × up = (-across_z, 0, across_x)
    fx = -across[:, 2]
    fz = across[:, 0]
    norm = np.hypot(fx, fz)
    safe = norm > 1e-6
    fx = np.where(safe, fx / np.where(safe, norm, 1.0), 0.0)
    fz = np.where(safe, fz / np.where(safe, norm, 1.0), 1.0)
    yaw = np.arctan2(fx, fz)
    return np.unwrap(yaw)


def _compute_bone_6d(local_joints: np.ndarray) -> np.ndarray:
    """为 21 个非根关节计算局部骨骼 6D 连续旋转表征，形状 (T, 21, 6)。"""
    t_len = local_joints.shape[0]
    rot6d = np.zeros((t_len, 21, 6), dtype=np.float64)
    ref_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ref_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for idx_j in range(1, 22):
        parent = _PARENT_MAP[idx_j]
        bone = local_joints[:, idx_j] - local_joints[:, parent]  # (T, 3)
        norms = np.linalg.norm(bone, axis=-1, keepdims=True)
        y_axis = np.where(norms > 1e-6, bone / np.where(norms > 1e-6, norms, 1.0), np.array([0.0, 1.0, 0.0]))

        # 构造与骨骼方向正交的局部右手基，取前两列作为 6D 旋转
        dot_x = np.abs(np.sum(y_axis * ref_x, axis=-1, keepdims=True))
        helper = np.where(dot_x < 0.9, ref_x, ref_z)
        z_axis = np.cross(helper, y_axis)
        z_norm = np.linalg.norm(z_axis, axis=-1, keepdims=True)
        z_axis = z_axis / np.maximum(z_norm, 1e-6)
        x_axis = np.cross(y_axis, z_axis)

        rot6d[:, idx_j - 1, 0:3] = x_axis
        rot6d[:, idx_j - 1, 3:6] = y_axis

    return rot6d


def joints_to_humanml3d_263(joints: np.ndarray) -> Tuple[np.ndarray, dict]:
    """将 (T, 22, 3) 或 (T, 24, 3) 三维关节序列编码为标准 HumanML3D (T, 263) 特征。"""
    arr = np.asarray(joints, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[1] < 22:
        raise ValueError(f"期望关节数组形状为 (T, >=22, 3)，实际收到 {arr.shape}")
    arr = arr[:, :22, :].copy()
    t_len = arr.shape[0]

    # 规范化起始位置到原点、起始朝向对准 +Z（保留原始变换到 transform 字典以便无损还原）
    yaw_raw = _estimate_root_yaw(arr)
    init_xz = arr[0, 0, [0, 2]].copy()
    init_yaw = float(yaw_raw[0])

    canon = arr.copy()
    canon[:, :, 0] -= init_xz[0]
    canon[:, :, 2] -= init_xz[1]
    canon = _rot_y_batch(canon, np.full((t_len, 22), -init_yaw))
    yaw = yaw_raw - init_yaw

    # 1. 根角速度 [0]（严格对齐官方 HumanML3D 半角四元数约定：r_rot_vel = -0.5 * Δyaw）
    r_rot_vel = np.zeros((t_len, 1), dtype=np.float64)
    if t_len > 1:
        delta_yaw = yaw[1:] - yaw[:-1]
        r_rot_vel[:-1, 0] = np.arcsin(np.clip(np.sin(-0.5 * delta_yaw), -1.0, 1.0))

    # 2. 根局部 XZ 线速度 [1:3]
    r_linear_vel = np.zeros((t_len, 2), dtype=np.float64)
    if t_len > 1:
        delta_xz = canon[1:, 0, [0, 2]] - canon[:-1, 0, [0, 2]]
        r_linear_vel[:-1] = _rot_y_2d(delta_xz, -yaw[:-1])

    # 3. 根高度 Y [3]
    r_y = canon[:, 0, 1:2]

    # 4. 根不变局部关节坐标 RIC [4:67] (21 * 3)
    root_xz_pad = np.zeros((t_len, 1, 3), dtype=np.float64)
    root_xz_pad[:, 0, 0] = canon[:, 0, 0]
    root_xz_pad[:, 0, 2] = canon[:, 0, 2]
    local_joints = _rot_y_batch(canon - root_xz_pad, -yaw[:, None])
    ric_data = local_joints[:, 1:, :].reshape(t_len, 63)

    # 5. 骨骼 6D 旋转 [67:193] (21 * 6)
    rot_data = _compute_bone_6d(local_joints).reshape(t_len, 126)

    # 6. 局部关节速度 [193:259] (22 * 3)
    local_vel = np.zeros((t_len, 22, 3), dtype=np.float64)
    if t_len > 1:
        vel_world = canon[1:] - canon[:-1]
        local_vel[:-1] = _rot_y_batch(vel_world, -yaw[:-1, None])
    local_vel_flat = local_vel.reshape(t_len, 66)

    # 7. 双脚接触标记 [259:263] (4)
    foot_contact = np.zeros((t_len, 4), dtype=np.float64)
    if t_len > 1:
        foot_pos = canon[:, FOOT_CONTACT_JOINTS, :]  # (T, 4, 3)
        foot_speed = np.zeros((t_len, 4), dtype=np.float64)
        foot_speed[:-1] = np.linalg.norm(foot_pos[1:] - foot_pos[:-1], axis=-1)
        foot_speed[-1] = foot_speed[-2]
        foot_height = foot_pos[:, :, 1]
        foot_contact = ((foot_speed < 0.025) & (foot_height < 0.14)).astype(np.float64)

    features = np.concatenate(
        [r_rot_vel, r_linear_vel, r_y, ric_data, rot_data, local_vel_flat, foot_contact],
        axis=-1,
    ).astype(np.float32)

    transform = {
        "init_x": float(init_xz[0]),
        "init_z": float(init_xz[1]),
        "init_yaw": init_yaw,
    }
    return features, transform


def recover_from_ric_263(
    features: np.ndarray,
    center_z: bool = False,
    official_half_angle: bool = True,
) -> np.ndarray:
    """将 HumanML3D (T, 263) 特征精确还原为 (T, 22, 3) 全局三维关节点坐标。

    参数:
        features: 形状 (T, 263) 的未归一化 HumanML3D 特征数组。
        center_z: 是否将根轨迹 Z 轴中点居中以便 3D 视口展示。
        official_half_angle: 默认 True，严格遵循官方 HumanML3D `recover_root_rot_pos`
            四元数半角逆旋转约定（world_yaw = -2 * cumsum(feat[:, 0])）。
    """
    feat = np.asarray(features, dtype=np.float64)
    if feat.ndim != 2 or feat.shape[1] != 263:
        raise ValueError(f"期望 HumanML3D 特征形状为 (T, 263)，实际收到 {feat.shape}")
    t_len = feat.shape[0]

    # 积分恢复每帧根朝向角 yaw（与官方 qrot(qinv([cos(a), 0, sin(a), 0]), v) 等价）
    r_rot_ang = np.zeros((t_len,), dtype=np.float64)
    if t_len > 1:
        r_rot_ang[1:] = np.cumsum(feat[:-1, 0])
    world_yaw = -2.0 * r_rot_ang if official_half_angle else r_rot_ang

    # 积分恢复每帧根位置 (x, y, z)
    r_pos = np.zeros((t_len, 3), dtype=np.float64)
    r_pos[:, 1] = feat[:, 3]
    if t_len > 1:
        world_delta_xz = _rot_y_2d(feat[:-1, 1:3], world_yaw[:-1])
        r_pos[1:, [0, 2]] = np.cumsum(world_delta_xz, axis=0)

    # 恢复 21 个非根关节全局坐标
    ric = feat[:, 4:67].reshape(t_len, 21, 3)
    world_non_root = _rot_y_batch(ric, world_yaw[:, None])
    world_non_root[:, :, 0] += r_pos[:, 0:1]
    world_non_root[:, :, 2] += r_pos[:, 2:3]

    joints = np.concatenate([r_pos[:, None, :], world_non_root], axis=1)
    if center_z and t_len > 0:
        z_mid = 0.5 * (joints[0, 0, 2] + joints[-1, 0, 2])
        joints[:, :, 2] -= z_mid
    return joints


def normalize_humanml3d_263(
    features: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """使用官方 HumanML3D Mean.npy / Std.npy 做 Z-score 归一化（供 SMooDi / MDM / DNO 输入）。"""
    feat = np.asarray(features, dtype=np.float32)
    m = np.asarray(mean, dtype=np.float32)
    s = np.maximum(np.asarray(std, dtype=np.float32), 1e-6)
    return (feat - m) / s


def denormalize_humanml3d_263(
    features_norm: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """使用官方 HumanML3D Mean.npy / Std.npy 反归一化回物理尺度 263 维特征（供 recover_from_ric 解码）。"""
    feat = np.asarray(features_norm, dtype=np.float32)
    m = np.asarray(mean, dtype=np.float32)
    s = np.asarray(std, dtype=np.float32)
    return feat * s + m


def load_motion_from_numpy_bytes(filename: str, raw_bytes: bytes, fps: int = 20) -> MotionSequence:
    """加载外部 .npy / .npz 真实开源动捕文件（支持 263 维 HumanML3D 与 22/24 关节坐标）。"""
    buf = io.BytesIO(raw_bytes)
    loaded = np.load(buf, allow_pickle=False)

    if isinstance(loaded, np.lib.npyio.NpzFile):
        arr = None
        for key in ("joints", "positions", "motion", "features", "data"):
            if key in loaded.files:
                arr = loaded[key]
                break
        if arr is None and loaded.files:
            arr = loaded[loaded.files[0]]
        if "fps" in loaded.files:
            try:
                fps = int(np.asarray(loaded["fps"]).item())
            except Exception:
                pass
        loaded.close()
    else:
        arr = loaded

    arr = np.asarray(arr)
    # 兼容带 batch 维度的 (1, T, 263) 或 (1, T, 22, 3)
    if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[2] == 263:
        arr = arr[0]
    elif arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim == 2 and arr.shape[1] == 263:
        joints = recover_from_ric_263(arr, center_z=True)
        return MotionSequence(
            fps=fps,
            joint_positions=joints,
            humanml3d_features=arr.astype(np.float32),
            metadata={"source_file": filename, "raw_format": "HumanML3D-263"},
        )

    if arr.ndim == 3 and arr.shape[2] == 3 and arr.shape[1] >= 22:
        joints = arr[:, :22, :].astype(np.float64)
        # 若轨迹偏移较大则做 Z 轴居中与地面贴合，便于 3D 视口展示
        z_mid = 0.5 * (joints[0, 0, 2] + joints[-1, 0, 2])
        joints[:, :, 2] -= z_mid
        min_y = float(np.min(joints[:, :, 1]))
        if min_y < -0.02 or min_y > 0.15:
            joints[:, :, 1] -= min_y
        feats, _ = joints_to_humanml3d_263(joints)
        return MotionSequence(
            fps=fps,
            joint_positions=joints,
            humanml3d_features=feats,
            metadata={"source_file": filename, "raw_format": f"SMPL-{arr.shape[1]}J"},
        )

    raise ValueError(
        f"不支持的数组形状 {arr.shape}。请提供 HumanML3D (T, 263) 或 3D 关节坐标 (T, 22/24, 3)。"
    )


class HumanML3DFormatConverter(BaseFormatConverter):
    """标准 SMPL <-> HumanML3D (22 关节 / 263 维) 可逆格式桥接器（真实实现）。"""

    name = "humanml3d_263_bridge"
    mode = "real"
    paper_ref = "HumanML3D (CVPR 2022) 263 维标准表示 + recover_from_ric 可逆还原"
    description = "真实完成 60fps->20fps 重采样、263 维 HumanML3D 编码/解码与 .npy/.npz 动捕文件解析"

    def normalize_to_humanml3d(
        self, motion: MotionSequence, target_fps: int = 20
    ) -> MotionSequence:
        joints = np.asarray(motion.joint_positions, dtype=np.float64)
        if joints.shape[1] > 22:
            joints = joints[:, :22, :]

        if motion.fps != target_fps and motion.num_frames > 1:
            duration = (motion.num_frames - 1) / max(motion.fps, 1)
            new_frames = max(2, int(round(duration * target_fps)) + 1)
            src_t = np.linspace(0.0, duration, motion.num_frames)
            dst_t = np.linspace(0.0, duration, new_frames)
            resampled = np.zeros((new_frames, 22, 3), dtype=np.float64)
            for j in range(22):
                for c in range(3):
                    resampled[:, j, c] = np.interp(dst_t, src_t, joints[:, j, c])
            joints = resampled

        feats, transform = joints_to_humanml3d_263(joints)

        return MotionSequence(
            fps=target_fps,
            joint_positions=joints,
            smpl_poses=motion.smpl_poses,
            humanml3d_features=feats,
            metadata={
                **motion.metadata,
                "normalized_fps": target_fps,
                "format": "HumanML3D-263",
                "canon_transform": transform,
            },
        )

    def features_to_joints(
        self, features: np.ndarray, fps: int = 20
    ) -> MotionSequence:
        joints = recover_from_ric_263(features, center_z=True)
        return MotionSequence(
            fps=fps,
            joint_positions=joints,
            humanml3d_features=np.asarray(features, dtype=np.float32),
            metadata={"recovered_by": self.name, "format": "HumanML3D-263"},
        )
