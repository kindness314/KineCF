"""三维人体运动物理合理性与反事实保真度量化评估库（纯 NumPy 实测，无虚构指标）。

覆盖主流论文评测维度（HumanML3D / PIP / DNO / SuperMotion）：
1. 反事实位移与因果隔离度：干预部位平均/峰值位移、未干预部位漂移、隔离度比值、根轨迹偏移；
2. 物理合理性：脚滑步率（Foot Skating Ratio）、地面穿透深度、骨骼长度一致性、三阶加加速度平滑度（Jerk）；
3. 运动学解剖角：左/右膝最大屈曲角、右肩最大抬举角、躯干平均前倾角及事实-反事实变化量；
4. 环境避障校验：障碍物最小净距、碰撞帧数、避障成功判定。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from backend.adapters.humanml3d_format import _estimate_root_yaw, _rot_y_batch
from backend.schemas import JOINT_NAMES, MotionSequence, SKELETON_EDGES

# 足部/踝部关节索引（用于脚滑步检测）
FOOT_JOINT_INDICES = (7, 8, 10, 11)  # left_ankle, right_ankle, left_foot, right_foot


def _safe_angle_deg(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """计算成对三维向量之间的夹角（度），输入形状 (..., 3)。"""
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    denom = np.maximum(nu * nv, 1e-8)
    cos_val = np.clip(np.sum(u * v, axis=-1) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos_val))


def compute_single_motion_physics(joints: np.ndarray, fps: int = 20) -> Dict[str, float]:
    """基于真实 (T, 22, 3) 三维关节坐标计算物理合理性与运动学解剖角。"""
    pts = np.asarray(joints, dtype=np.float64)
    num_frames = int(pts.shape[0])
    dt = 1.0 / max(int(fps), 1)

    # 1. 脚滑步率（高度 < 0.055m 且水平速度 > 0.15 m/s 的帧占比）
    foot_skating_ratio = 0.0
    foot_skate_cm_s = 0.0
    if num_frames >= 2:
        foot_pts = pts[:, FOOT_JOINT_INDICES, :]  # (T, 4, 3)
        horiz_disp = np.linalg.norm(
            foot_pts[1:, :, [0, 2]] - foot_pts[:-1, :, [0, 2]], axis=-1
        )  # (T-1, 4)
        horiz_speed = horiz_disp / dt  # m/s
        foot_h = 0.5 * (foot_pts[1:, :, 1] + foot_pts[:-1, :, 1])
        grounded = foot_h < 0.055
        skating = grounded & (horiz_speed > 0.15)
        frame_skating = np.any(skating, axis=1)
        foot_skating_ratio = float(np.mean(frame_skating) * 100.0)
        if np.any(grounded):
            foot_skate_cm_s = float(np.mean(horiz_speed[grounded]) * 100.0)

    # 2. 地面穿透（y < 0 的深度，单位 cm）
    penetration = np.maximum(0.0, -pts[:, :, 1]) * 100.0
    mean_penetration_cm = float(np.mean(penetration))
    max_penetration_cm = float(np.max(penetration)) if penetration.size else 0.0

    # 3. 骨架长度稳定性（21 条骨骼边在时间轴上的标准差均值，单位 mm）
    edge_stds_mm: List[float] = []
    for p_idx, c_idx in SKELETON_EDGES:
        lengths = np.linalg.norm(pts[:, c_idx, :] - pts[:, p_idx, :], axis=-1)
        edge_stds_mm.append(float(np.std(lengths) * 1000.0))
    bone_length_std_mm = float(np.mean(edge_stds_mm)) if edge_stds_mm else 0.0

    # 4. 运动平滑度（三阶差分 Jerk 幅值均值，单位 m/s^3）
    mean_jerk = 0.0
    if num_frames >= 4:
        vel = np.diff(pts, axis=0) / dt
        acc = np.diff(vel, axis=0) / dt
        jerk = np.diff(acc, axis=0) / dt
        mean_jerk = float(np.mean(np.linalg.norm(jerk, axis=-1)))

    # 5. 关键解剖关节角（度）
    # 膝盖屈曲角：0° 为伸直，90° 为直角屈膝
    l_thigh = pts[:, 1, :] - pts[:, 4, :]  # knee -> hip
    l_shin = pts[:, 7, :] - pts[:, 4, :]   # knee -> ankle
    l_knee_flex = 180.0 - _safe_angle_deg(l_thigh, l_shin)

    r_thigh = pts[:, 2, :] - pts[:, 5, :]
    r_shin = pts[:, 8, :] - pts[:, 5, :]
    r_knee_flex = 180.0 - _safe_angle_deg(r_thigh, r_shin)

    # 右肩抬举角：相对于垂直向下方向 [0, -1, 0]，0° 为自然下垂，180° 为竖直高举
    r_upper_arm = pts[:, 19, :] - pts[:, 17, :]  # right_shoulder -> right_elbow
    down_vec = np.broadcast_to(np.array([0.0, -1.0, 0.0]), r_upper_arm.shape)
    r_shoulder_elev = _safe_angle_deg(r_upper_arm, down_vec)

    # 躯干前倾角：pelvis -> spine3 与竖直向上 [0, 1, 0] 的夹角
    spine_vec = pts[:, 9, :] - pts[:, 0, :]
    up_vec = np.broadcast_to(np.array([0.0, 1.0, 0.0]), spine_vec.shape)
    spine_lean = _safe_angle_deg(spine_vec, up_vec)

    return {
        "foot_skating_ratio_pct": round(foot_skating_ratio, 2),
        "foot_skate_cm_s": round(foot_skate_cm_s, 2),
        "ground_penetration_cm": round(mean_penetration_cm, 3),
        "max_ground_penetration_cm": round(max_penetration_cm, 3),
        "bone_length_std_mm": round(bone_length_std_mm, 3),
        "mean_jerk_m_s3": round(mean_jerk, 2),
        "left_knee_max_flex_deg": round(float(np.max(l_knee_flex)), 2),
        "right_knee_max_flex_deg": round(float(np.max(r_knee_flex)), 2),
        "right_shoulder_max_elev_deg": round(float(np.max(r_shoulder_elev)), 2),
        "spine_mean_lean_deg": round(float(np.mean(spine_lean)), 2),
    }


def compute_obstacle_metrics(
    factual_joints: np.ndarray,
    cf_joints: np.ndarray,
    obstacle: Optional[Dict[str, float]],
) -> Optional[Dict[str, Any]]:
    """计算障碍物规避净距与碰撞帧统计（仅在存在障碍物时返回）。"""
    if not obstacle:
        return None
    ox = float(obstacle.get("x", 0.0))
    oz = float(obstacle.get("z", 0.0))
    radius = float(obstacle.get("radius", 0.4))
    center = np.array([ox, oz], dtype=np.float64)

    f_dist = np.linalg.norm(factual_joints[:, 0, [0, 2]] - center, axis=-1) - radius
    c_dist = np.linalg.norm(cf_joints[:, 0, [0, 2]] - center, axis=-1) - radius

    f_collisions = int(np.sum(f_dist < 0.0))
    c_collisions = int(np.sum(c_dist < 0.0))
    return {
        "factual_min_clearance_cm": round(float(np.min(f_dist) * 100.0), 2),
        "factual_collision_frames": f_collisions,
        "cf_min_clearance_cm": round(float(np.min(c_dist) * 100.0), 2),
        "cf_collision_frames": c_collisions,
        "avoidance_success": c_collisions == 0,
    }


def compute_counterfactual_metrics(
    factual: MotionSequence,
    cf: MotionSequence,
    intervened_indices: List[int],
    obstacle: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """基于实测 (T, 22, 3) 坐标计算完整的反事实位移、物理合理性与解剖角指标。"""
    t_min = min(factual.num_frames, cf.num_frames)
    f_j = np.asarray(factual.joint_positions[:t_min], dtype=np.float64)
    c_j = np.asarray(cf.joint_positions[:t_min], dtype=np.float64)

    # 逐帧逐关节欧氏位移（单位：厘米）
    diff_cm = np.linalg.norm(c_j - f_j, axis=-1) * 100.0  # (T, 22)
    per_joint_mean = np.mean(diff_cm, axis=0)
    per_joint_peak = np.max(diff_cm, axis=0)

    iv_set = set(intervened_indices)
    non_iv_indices = [idx for idx in range(22) if idx not in iv_set]

    iv_mean = float(np.mean(diff_cm[:, intervened_indices])) if intervened_indices else 0.0
    iv_peak = float(np.max(diff_cm[:, intervened_indices])) if intervened_indices else 0.0
    non_iv_mean = float(np.mean(diff_cm[:, non_iv_indices])) if non_iv_indices else 0.0
    root_xz_delta = float(
        np.mean(np.linalg.norm(c_j[:, 0, [0, 2]] - f_j[:, 0, [0, 2]], axis=-1)) * 100.0
    )

    # 骨盆根不变局部坐标系下的未干预漂移（剥离全局绕障平移与转向，衡量局部肢体习惯保真度）
    f_yaw = _estimate_root_yaw(f_j)
    c_yaw = _estimate_root_yaw(c_j)
    f_local = _rot_y_batch(f_j - f_j[:, 0:1, :], -f_yaw[:, None])
    c_local = _rot_y_batch(c_j - c_j[:, 0:1, :], -c_yaw[:, None])
    local_diff_cm = np.linalg.norm(c_local - f_local, axis=-1) * 100.0
    local_non_iv_mean = float(np.mean(local_diff_cm[:, non_iv_indices])) if non_iv_indices else 0.0

    # 反事实隔离度：受干预关节响应 / (未干预漂移 + 0.1cm 稳定项)
    isolation_ratio = float(iv_mean / max(non_iv_mean, 0.1)) if non_iv_indices else 1.0
    local_isolation_ratio = float(iv_mean / max(local_non_iv_mean, 0.1)) if non_iv_indices else 1.0

    joint_table = []
    for idx, jname in enumerate(JOINT_NAMES):
        joint_table.append({
            "index": idx,
            "name": jname,
            "mean_cm": round(float(per_joint_mean[idx]), 2),
            "peak_cm": round(float(per_joint_peak[idx]), 2),
            "intervened": idx in iv_set,
        })
    joint_table.sort(key=lambda r: r["mean_cm"], reverse=True)

    f_phys = compute_single_motion_physics(f_j, fps=factual.fps)
    c_phys = compute_single_motion_physics(c_j, fps=cf.fps)
    kinematic_deltas = {
        "left_knee_max_flex_delta_deg": round(
            c_phys["left_knee_max_flex_deg"] - f_phys["left_knee_max_flex_deg"], 2
        ),
        "right_shoulder_max_elev_delta_deg": round(
            c_phys["right_shoulder_max_elev_deg"] - f_phys["right_shoulder_max_elev_deg"], 2
        ),
        "spine_mean_lean_delta_deg": round(
            c_phys["spine_mean_lean_deg"] - f_phys["spine_mean_lean_deg"], 2
        ),
    }

    return {
        "frames": t_min,
        "fps": factual.fps,
        "mean_joint_disp_cm": round(float(np.mean(diff_cm)), 2),
        "intervened_mean_disp_cm": round(iv_mean, 2),
        "intervened_peak_disp_cm": round(iv_peak, 2),
        "unintervened_drift_cm": round(non_iv_mean, 2),
        "local_unintervened_drift_cm": round(local_non_iv_mean, 2),
        "isolation_ratio": round(isolation_ratio, 2),
        "local_isolation_ratio": round(local_isolation_ratio, 2),
        "root_xz_delta_cm": round(root_xz_delta, 2),
        "per_frame_mean_cm": [round(float(v), 2) for v in np.mean(diff_cm, axis=1)],
        "joint_diffs": joint_table,
        "factual_physics": f_phys,
        "cf_physics": c_phys,
        "kinematic_deltas": kinematic_deltas,
        "obstacle_eval": compute_obstacle_metrics(f_j, c_j, obstacle),
    }
