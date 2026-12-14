"""稀疏 6-IMU 数据解析、旋转表示转换与 T-pose 静态标定模块（纯 NumPy）。

对齐 TransPose / PIP / PNP 标准预处理流程：
1. 支持多种原始输入：
   - CSV（18 列纯加速度 / 36 列加速度+欧拉角 / 42 列加速度+四元数，兼容首列时间戳）；
   - JSON（含 acceleration 与可选 orientation）；
   - NPZ（兼容 DIP-IMU / PIP 格式的 acc + ori 张量）。
2. 提供四元数 / 欧拉角 ↔ SO(3) 旋转矩阵的精确转换与 SVD 正交投影；
3. 提供标准 T-pose 静态标定：消除传感器佩戴初始偏转与重力加速度直流偏置，
   输出可直接喂给 PIP / PNP 的 (T, 6, 3) 自由加速度与 (T, 6, 3, 3) 世界系旋转矩阵。
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, Optional, Tuple
import numpy as np

from backend.schemas import IMUSequence


def project_to_so3(mat: np.ndarray) -> np.ndarray:
    """使用 SVD 将任意 3x3（或批量 ...,3,3）矩阵投影到合法 SO(3) 旋转矩阵。"""
    m = np.asarray(mat, dtype=np.float64)
    u, _, vt = np.linalg.svd(m)
    rot = u @ vt
    det = np.linalg.det(rot)
    if np.ndim(det) == 0:
        if det < 0:
            u[:, -1] *= -1.0
            rot = u @ vt
    else:
        neg = det < 0
        if np.any(neg):
            u[neg, :, -1] *= -1.0
            rot = u @ vt
    return rot


def quat_to_rotmat(quat_wxyz: np.ndarray) -> np.ndarray:
    """将四元数 [w, x, y, z] (..., 4) 转为旋转矩阵 (..., 3, 3)。"""
    q = np.asarray(quat_wxyz, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    # 全零四元数安全退化为单位四元数
    zero_mask = norm[..., 0] < 1e-8
    q = np.where(norm < 1e-8, 0.0, q / np.maximum(norm, 1e-8))
    if np.any(zero_mask):
        q[..., 0] = np.where(zero_mask, 1.0, q[..., 0])

    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    row0 = np.stack([r00, r01, r02], axis=-1)
    row1 = np.stack([r10, r11, r12], axis=-1)
    row2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def euler_xyz_to_rotmat(euler_rad: np.ndarray) -> np.ndarray:
    """将 XYZ 欧拉角（弧度，(..., 3)）转为旋转矩阵 (..., 3, 3)。"""
    e = np.asarray(euler_rad, dtype=np.float64)
    rx, ry, rz = e[..., 0], e[..., 1], e[..., 2]
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    r00 = cy * cz
    r01 = -cy * sz
    r02 = sy
    r10 = sx * sy * cz + cx * sz
    r11 = -sx * sy * sz + cx * cz
    r12 = -sx * cy
    r20 = -cx * sy * cz + sx * sz
    r21 = cx * sy * sz + sx * cz
    r22 = cx * cy

    row0 = np.stack([r00, r01, r02], axis=-1)
    row1 = np.stack([r10, r11, r12], axis=-1)
    row2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def orientations_to_rotmat(orientation: Optional[np.ndarray], num_frames: int) -> np.ndarray:
    """将任意合法朝向张量规范化为 (T, 6, 3, 3) SO(3) 旋转矩阵。"""
    if orientation is None:
        return np.broadcast_to(np.eye(3, dtype=np.float64), (num_frames, 6, 3, 3)).copy()

    ori = np.asarray(orientation, dtype=np.float64)
    if ori.ndim == 4 and ori.shape[1:] == (6, 3, 3):
        return project_to_so3(ori)
    if ori.ndim == 3 and ori.shape[1:] == (6, 4):
        return quat_to_rotmat(ori)
    if ori.ndim == 3 and ori.shape[1:] == (6, 3):
        # 若幅值超过 2*pi，则按角度制自动转为弧度
        if float(np.max(np.abs(ori))) > 2.0 * np.pi + 0.1:
            ori = np.radians(ori)
        return euler_xyz_to_rotmat(ori)

    return np.broadcast_to(np.eye(3, dtype=np.float64), (num_frames, 6, 3, 3)).copy()


def calibrate_tpose(
    acc_raw: np.ndarray,
    ori_raw: Optional[np.ndarray] = None,
    calib_frames: int = 30,
    acc_in_sensor_frame: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """执行标准 6-IMU T-pose 静态标定（参考 TransPose / PIP 标定流程）。

    参数:
        acc_raw: (T, 6, 3) 原始三轴加速度 (m/s^2)
        ori_raw: 可选 (T, 6, 3, 3) / (T, 6, 4) / (T, 6, 3) 传感器朝向
        calib_frames: 序列开头静止 T-pose 帧数（默认 30 帧，约 0.5s @ 60Hz）
        acc_in_sensor_frame: 原始加速度是否处于传感器局部坐标系

    返回:
        acc_cal: (T, 6, 3) 去除重力与安装偏转后的全局自由加速度
        ori_cal: (T, 6, 3, 3) 标定对齐至 SMPL 骨骼坐标系的旋转矩阵
        calib_info: 标定诊断信息（静态重力估计幅值、标定帧数等）
    """
    acc = np.asarray(acc_raw, dtype=np.float64)
    if acc.ndim != 3 or acc.shape[1:] != (6, 3):
        raise ValueError(f"加速度张量形状应为 (T, 6, 3)，当前为 {acc.shape}")

    num_frames = int(acc.shape[0])
    n_cal = max(1, min(int(calib_frames), num_frames))
    ori_mat = orientations_to_rotmat(ori_raw, num_frames)  # (T, 6, 3, 3)

    # 1. 计算每个传感器在 T-pose 静态窗口内的平均旋转矩阵（SVD 投影回 SO(3)）
    init_mean = np.mean(ori_mat[:n_cal], axis=0)  # (6, 3, 3)
    r_init = project_to_so3(init_mean)  # (6, 3, 3)
    r_init_inv = np.swapaxes(r_init, -1, -2)  # R^T

    # 2. 消除安装偏转：R_bone(t) = R_sensor(t) @ R_init^T，保证 T-pose 时刻近似 I_3
    ori_cal = np.einsum("tsij,sjk->tsik", ori_mat, r_init_inv)
    ori_cal = project_to_so3(ori_cal)

    # 3. 转换加速度到世界系（传感器局部系 -> 世界系必须乘原始传感器旋转 ori_mat），
    #    再用 T-pose 静态窗口均值去除重力向量与直流零偏
    if acc_in_sensor_frame:
        acc_world = np.einsum("tsij,tsj->tsi", ori_mat, acc)
    else:
        acc_world = acc.copy()

    gravity_est = np.mean(acc_world[:n_cal], axis=0, keepdims=True)  # (1, 6, 3)
    acc_cal = acc_world - gravity_est

    grav_norms = np.linalg.norm(gravity_est[0], axis=-1)
    calib_info = {
        "calibrated": True,
        "calib_frames": n_cal,
        "acc_in_sensor_frame": acc_in_sensor_frame,
        "mean_gravity_est_m_s2": round(float(np.mean(grav_norms)), 3),
        "tpose_residual_acc_m_s2": round(float(np.mean(np.linalg.norm(acc_cal[:n_cal], axis=-1))), 4),
    }
    return acc_cal, ori_cal, calib_info


def parse_imu_bytes(
    filename: str,
    raw_bytes: bytes,
    apply_tpose_calib: bool = False,
    calib_frames: int = 30,
) -> IMUSequence:
    """统一解析 6-IMU 上传文件（.csv / .json / .npz），自动识别加速度与朝向通道。"""
    lower = filename.lower()
    fps = 60
    acc: Optional[np.ndarray] = None
    ori: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = {"raw_format": "unknown"}

    if lower.endswith(".npz"):
        data = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
        for key in ("acc", "acceleration", "imu_acc"):
            if key in data:
                acc = np.asarray(data[key], dtype=np.float64)
                break
        for key in ("ori", "orientation", "rot", "imu_ori"):
            if key in data:
                ori = np.asarray(data[key], dtype=np.float64)
                break
        if "fps" in data:
            fps = int(np.asarray(data["fps"]).reshape(-1)[0])
        if acc is None or acc.ndim != 3 or acc.shape[1:] != (6, 3):
            raise ValueError("NPZ 文件中未找到合法的 (T, 6, 3) 加速度数组（键名 acc / acceleration）")
        metadata["raw_format"] = "imu_npz"
    elif lower.endswith(".json"):
        text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
        obj = json.loads(text)
        fps = int(obj.get("fps", 60))
        acc_arr = np.asarray(obj.get("acceleration", []), dtype=np.float64)
        if acc_arr.ndim != 3 or acc_arr.shape[1:] != (6, 3):
            acc_arr = np.zeros((120, 6, 3), dtype=np.float64)
        acc = acc_arr
        if "orientation" in obj and obj["orientation"] is not None:
            ori = np.asarray(obj["orientation"], dtype=np.float64)
        metadata = dict(obj.get("metadata", {}))
        metadata["raw_format"] = "imu_json"
    else:
        text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
        reader = csv.reader(io.StringIO(text))
        rows = []
        for row in reader:
            vals = []
            for cell in row:
                try:
                    vals.append(float(cell.strip()))
                except ValueError:
                    vals = []
                    break
            if len(vals) >= 18:
                rows.append(vals)

        if not rows:
            acc = np.zeros((120, 6, 3), dtype=np.float64)
            metadata["raw_format"] = "imu_csv_empty_fallback"
        else:
            n_cols = min(len(r) for r in rows)
            mat = np.asarray([r[-n_cols:] for r in rows], dtype=np.float64)
            if n_cols >= 42:
                # 6 传感器 × (3 acc + 4 quat) = 42 列（兼容首列时间戳）
                block = mat[:, -42:].reshape(-1, 6, 7)
                acc = block[:, :, :3]
                ori = block[:, :, 3:7]
                metadata["raw_format"] = "imu_csv_acc_quat_42"
            elif n_cols >= 36:
                # 6 传感器 × (3 acc + 3 euler) = 36 列
                block = mat[:, -36:].reshape(-1, 6, 6)
                acc = block[:, :, :3]
                ori = block[:, :, 3:6]
                metadata["raw_format"] = "imu_csv_acc_euler_36"
            else:
                acc = mat[:, -18:].reshape(-1, 6, 3)
                metadata["raw_format"] = "imu_csv_acc_18"

    if apply_tpose_calib and acc is not None:
        acc, ori_mat, cal_info = calibrate_tpose(acc, ori, calib_frames=calib_frames)
        ori = ori_mat
        metadata["calibration"] = cal_info
    elif ori is not None and acc is not None:
        ori = orientations_to_rotmat(ori, acc.shape[0])

    return IMUSequence(
        source_name=filename,
        fps=fps,
        acceleration=acc,
        orientation=ori,
        metadata=metadata,
    )
