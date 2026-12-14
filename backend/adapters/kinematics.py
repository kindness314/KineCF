"""程序化 22 关节 SMPL/HumanML3D 人体运动学合成器（仅用于演示壳 Mock 阶段）。

坐标系约定（与 HumanML3D / Three.js 一致）：
- X 轴：人体左侧为正（世界向右/左）
- Y 轴：竖直向上，地面为 y = 0.0 m
- Z 轴：前进方向为正
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# 近似 1.72m 成年人的分段骨骼长度（单位：米）
HIP_HALF_WIDTH = 0.105
THIGH_LEN = 0.42
SHIN_LEN = 0.41
FOOT_LEN = 0.13
FOOT_HEIGHT = 0.05
SPINE1_LEN = 0.14
SPINE2_LEN = 0.16
SPINE3_LEN = 0.16
NECK_LEN = 0.11
HEAD_LEN = 0.16
COLLAR_X = 0.09
SHOULDER_X = 0.19
UPPER_ARM_LEN = 0.29
FOREARM_LEN = 0.26


def infer_action_type(prompt: str) -> str:
    """从中文或英文文本指令中识别基础动作类别（占位解析）。"""
    text = (prompt or "").lower()
    if any(k in text for k in ["跑", "jog", "run", "sprint"]):
        return "jog"
    if any(k in text for k in ["捡", "拾", "弯腰", "pick", "bend"]):
        return "pick_up"
    if any(k in text for k in ["深蹲", "下蹲", "squat"]):
        return "squat"
    if any(k in text for k in ["挥手", "招手", "打招呼", "wave", "greet"]):
        return "wave_walk"
    return "walk"


def _rot_y(vec: np.ndarray, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    x, y, z = vec[0], vec[1], vec[2]
    return np.array([c * x + s * z, y, -s * x + c * z], dtype=np.float64)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return float(t * t * (3.0 - 2.0 * t))


def _window_envelope(u: float, start: float = 0.18, end: float = 0.85, ramp: float = 0.12) -> float:
    up = _smoothstep(start, start + ramp, u)
    down = 1.0 - _smoothstep(end - ramp, end, u)
    return float(up * down)


def synthesize_motion(
    prompt: str,
    traits: Dict[str, float],
    duration_sec: float = 4.0,
    fps: int = 20,
    seed: int = 42,
    intervention: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, List[int], Optional[Dict[str, float]]]:
    """生成 (T, 22, 3) 三维人体关节点序列。

    为了保证反事实“控制变量”性质：
    相同的 (prompt, seed, duration_sec, fps) 产生完全相同的基底时间相位与随机微扰，
    只有 traits 或 intervention 改变时，对应受影响部位才会发生变化。
    """
    action = infer_action_type(prompt)
    num_frames = max(20, int(round(duration_sec * fps)))
    rng = np.random.default_rng(seed)

    # 锁定基底随机微扰（模拟扩散模型的底层噪声 z_T）
    base_phase = float(rng.uniform(0.0, 0.35))
    micro_sway_phase = float(rng.uniform(0.0, 2.0 * np.pi))

    # 个体风格参数
    cadence = float(traits.get("cadence", 1.05))           # 步频 (Hz)
    stride_scale = float(traits.get("stride_scale", 1.0))  # 步幅倍率
    torso_lean = float(traits.get("torso_lean", 0.06))     # 躯干前倾角 (rad)
    arm_swing = float(traits.get("arm_swing", 0.55))       # 摆臂幅度
    lateral_sway = float(traits.get("lateral_sway", 0.032))  # 左右重心晃动 (m)
    shoulder_hunch = float(traits.get("shoulder_hunch", 0.0))  # 耸肩/含胸偏移

    # 动作基础倍率
    if action == "jog":
        cadence *= 1.48
        stride_scale *= 1.32
        arm_swing *= 1.35
        torso_lean += 0.14
        forward_speed = 1.55 * stride_scale * (cadence / 1.45)
    elif action == "squat":
        forward_speed = 0.0
    elif action == "pick_up":
        forward_speed = 0.72 * stride_scale
    else:
        forward_speed = 0.92 * stride_scale * (cadence / 1.05)

    # 解析干预
    iv_kind = (intervention or {}).get("kind")
    iv_joint = (intervention or {}).get("target_joint", "left_knee")
    iv_strength = float((intervention or {}).get("strength", 0.75))
    iv_edit = (intervention or {}).get("edit_action", "wave_right_hand")
    obstacle: Optional[Dict[str, float]] = None
    intervened_joints: List[int] = []

    if iv_kind == "joint_constraint":
        if iv_joint == "left_knee":
            intervened_joints = [1, 4, 7, 10]
        elif iv_joint == "right_shoulder":
            intervened_joints = [14, 17, 19, 21]
        elif iv_joint == "spine":
            intervened_joints = [3, 6, 9, 12, 15]
    elif iv_kind == "text_edit":
        if iv_edit == "wave_right_hand":
            intervened_joints = [14, 17, 19, 21]
        elif iv_edit == "carry_box":
            intervened_joints = [16, 17, 18, 19, 20, 21]
        elif iv_edit == "turn_head_left":
            intervened_joints = [12, 15]
    elif iv_kind == "trajectory_avoid":
        ox = float((intervention or {}).get("obstacle_x", 0.0))
        oz = float((intervention or {}).get("obstacle_z", 1.65))
        orad = float((intervention or {}).get("obstacle_radius", 0.42))
        obstacle = {"x": ox, "z": oz, "radius": orad}
        intervened_joints = [0, 1, 2, 7, 8, 10, 11]
    elif iv_kind == "swap_persona":
        intervened_joints = [3, 6, 9, 16, 17, 18, 19, 20, 21]

    joints = np.zeros((num_frames, 22, 3), dtype=np.float64)

    # 先预计算整条根轨迹 (x, z) 与朝向 yaw，便于做平滑绕障切线计算
    t_arr = np.linspace(0.0, duration_sec, num_frames)
    u_arr = t_arr / max(duration_sec, 1e-6)
    root_x = np.zeros(num_frames, dtype=np.float64)
    root_z = np.zeros(num_frames, dtype=np.float64)

    for i, (t, u) in enumerate(zip(t_arr, u_arr)):
        if action == "squat":
            z = 0.0
        elif action == "pick_up":
            # 前 40% 走到目标处，中间停下弯腰捡起，后 25% 继续走
            walk_u = min(u, 0.40) + max(0.0, u - 0.75)
            z = forward_speed * duration_sec * walk_u
        else:
            z = forward_speed * t

        phase = 2.0 * np.pi * cadence * t + base_phase
        x = lateral_sway * np.sin(phase) + 0.008 * np.sin(0.7 * phase + micro_sway_phase)

        # 轨迹避障干预：平滑绕开障碍物
        if iv_kind == "trajectory_avoid" and obstacle is not None:
            dz = z - obstacle["z"]
            sigma = max(0.55, obstacle["radius"] * 1.55)
            detour_amp = (obstacle["radius"] + 0.48) * (0.55 + 0.45 * iv_strength)
            # 若障碍物偏右则向左绕，否则向右绕（正 X 为左，负 X 为右）
            side = 1.0 if obstacle["x"] <= 0.05 else -1.0
            x += side * detour_amp * np.exp(-0.5 * (dz / sigma) ** 2)

        root_x[i] = x
        root_z[i] = z

    # 居中 Z 轴便于 3D 镜头观察（使起点在 -Z 侧、中点靠近原点）
    z_mid = 0.5 * (root_z[0] + root_z[-1]) if action != "squat" else 0.0
    root_z -= z_mid
    if obstacle is not None:
        obstacle["z"] = round(obstacle["z"] - z_mid, 3)

    # 计算朝向角 yaw（沿运动切线）
    yaw_arr = np.zeros(num_frames, dtype=np.float64)
    if action != "squat":
        dx = np.gradient(root_x)
        dz = np.gradient(root_z)
        speed_2d = np.hypot(dx, dz)
        for i in range(num_frames):
            if speed_2d[i] > 1e-4:
                yaw_arr[i] = float(np.arctan2(dx[i], dz[i]))
            elif i > 0:
                yaw_arr[i] = yaw_arr[i - 1]

    # 逐帧前向运动学计算 22 个关节坐标
    for i in range(num_frames):
        t = float(t_arr[i])
        u = float(u_arr[i])
        phase = 2.0 * np.pi * cadence * t + base_phase
        yaw = float(yaw_arr[i])

        # 1) 判断当前帧处于行走还是弯腰/深蹲
        squat_depth = 0.0
        bend_angle = 0.0
        walk_blend = 1.0

        if action == "squat":
            walk_blend = 0.0
            squat_cycle = 0.5 - 0.5 * np.cos(2.0 * np.pi * 0.5 * t)
            squat_depth = 0.34 * squat_cycle
            bend_angle = 0.42 * squat_cycle
        elif action == "pick_up":
            env = _window_envelope(u, start=0.36, end=0.78, ramp=0.12)
            walk_blend = 1.0 - env
            squat_depth = 0.24 * env
            bend_angle = 0.85 * env

        # 2) 左/右腿步态关节角（髋屈伸 + 膝屈曲）
        hip_amp = (0.48 if action == "jog" else 0.34) * stride_scale * walk_blend
        knee_amp = (0.95 if action == "jog" else 0.56) * walk_blend

        l_hip_pitch = hip_amp * np.sin(phase)
        r_hip_pitch = hip_amp * np.sin(phase + np.pi)

        l_knee_bend = max(0.05, knee_amp * max(0.0, np.sin(phase - 0.65))) + 1.35 * squat_depth
        r_knee_bend = max(0.05, knee_amp * max(0.0, np.sin(phase + np.pi - 0.65))) + 1.35 * squat_depth

        # 左膝受限干预（反事实：左膝弯曲幅度受限 + 轻微跛行代偿）
        limp_pelvis_drop = 0.0
        if iv_kind == "joint_constraint" and iv_joint == "left_knee":
            keep = max(0.12, 1.0 - 0.85 * iv_strength)
            l_knee_bend = 0.06 + (l_knee_bend - 0.05) * keep
            l_hip_pitch *= (0.55 + 0.45 * keep)
            # 左脚支撑期骨盆轻微侧倾/下沉代偿
            limp_pelvis_drop = -0.055 * iv_strength * max(0.0, -np.sin(phase))

        # 骨盆高度（由腿长与上下起伏决定）
        bounce = (0.048 if action == "jog" else 0.024) * walk_blend * abs(np.cos(phase))
        pelvis_y = 0.90 - squat_depth + bounce + limp_pelvis_drop
        pelvis = np.array([root_x[i], pelvis_y, root_z[i]], dtype=np.float64)

        # 构建局部坐标辅助函数：将局部 (lx, ly, lz) 旋转 yaw 并加到父节点
        def to_world(origin: np.ndarray, local_vec: np.ndarray) -> np.ndarray:
            return origin + _rot_y(local_vec, yaw)

        # 3) 双腿关节
        l_hip = to_world(pelvis, np.array([HIP_HALF_WIDTH, -0.03, 0.0]))
        r_hip = to_world(pelvis, np.array([-HIP_HALF_WIDTH, -0.03, 0.0]))

        def build_leg(hip_pos: np.ndarray, hip_pitch: float, knee_bend: float, side_sign: float):
            # 大腿方向（前摆为 +Z）
            thigh_local = np.array([
                0.015 * side_sign,
                -THIGH_LEN * np.cos(hip_pitch),
                THIGH_LEN * np.sin(hip_pitch),
            ])
            knee = to_world(hip_pos, thigh_local)

            # 小腿方向（向后屈膝）
            shin_angle = hip_pitch - knee_bend
            shin_local = np.array([
                0.0,
                -SHIN_LEN * np.cos(shin_angle),
                SHIN_LEN * np.sin(shin_angle),
            ])
            ankle = to_world(knee, shin_local)

            # 脚掌（贴地夹持，防止穿模）
            foot_pitch = np.clip(shin_angle * 0.35, -0.35, 0.35)
            foot_local = np.array([
                0.0,
                -FOOT_HEIGHT * np.cos(foot_pitch),
                FOOT_LEN * np.cos(foot_pitch),
            ])
            foot = to_world(ankle, foot_local)
            return knee, ankle, foot

        l_knee, l_ankle, l_foot = build_leg(l_hip, l_hip_pitch, l_knee_bend, +1.0)
        r_knee, r_ankle, r_foot = build_leg(r_hip, r_hip_pitch, r_knee_bend, -1.0)

        # 4) 脊柱与头部（受个体前倾 + 弯腰/脊柱受限干预控制）
        cur_lean = torso_lean + bend_angle
        if iv_kind == "joint_constraint" and iv_joint == "spine":
            # 脊柱僵直/明显前屈负荷干预
            cur_lean += 0.36 * iv_strength

        torso_twist = 0.08 * walk_blend * np.sin(phase)
        pelvis_roll = 0.04 * walk_blend * np.sin(phase) + (0.09 * iv_strength * max(0.0, -np.sin(phase)) if (iv_kind == "joint_constraint" and iv_joint == "left_knee") else 0.0)

        def spine_step(origin: np.ndarray, length: float, lean_factor: float) -> np.ndarray:
            ang = cur_lean * lean_factor
            local = np.array([
                length * np.sin(pelvis_roll) * 0.4,
                length * np.cos(ang),
                length * np.sin(ang),
            ])
            return to_world(origin, local)

        spine1 = spine_step(pelvis, SPINE1_LEN, 0.55)
        spine2 = spine_step(spine1, SPINE2_LEN, 0.85)
        spine3 = spine_step(spine2, SPINE3_LEN, 1.0)
        neck = spine_step(spine3, NECK_LEN, 0.72)

        # 头部转动（默认略微看向前方；若 text_edit == turn_head_left 则明显向左转头）
        head_yaw_offset = 0.0
        if iv_kind == "text_edit" and iv_edit == "turn_head_left":
            head_yaw_offset = 0.85 * _window_envelope(u, start=0.15, end=0.88, ramp=0.12) * iv_strength
        head_local = np.array([
            0.06 * np.sin(head_yaw_offset),
            HEAD_LEN * np.cos(cur_lean * 0.35),
            HEAD_LEN * np.sin(cur_lean * 0.35) + 0.05 * np.cos(head_yaw_offset),
        ])
        head = to_world(neck, head_local)

        # 5) 双肩与双臂
        def collar_shoulder(side_sign: float):
            c_loc = np.array([
                side_sign * COLLAR_X,
                0.02 + shoulder_hunch * 0.02,
                0.02 * side_sign * torso_twist + 0.02 * cur_lean,
            ])
            s_loc = np.array([
                side_sign * (SHOULDER_X - COLLAR_X),
                -0.015 - shoulder_hunch * 0.01,
                0.05 * side_sign * torso_twist,
            ])
            col = to_world(spine3, c_loc)
            sh = to_world(col, s_loc)
            return col, sh

        l_collar, l_shoulder = collar_shoulder(+1.0)
        r_collar, r_shoulder = collar_shoulder(-1.0)

        # 默认自然摆臂（与对侧腿同相）
        l_arm_pitch = arm_swing * 0.55 * walk_blend * np.sin(phase + np.pi)
        r_arm_pitch = arm_swing * 0.55 * walk_blend * np.sin(phase)
        l_elbow_bend = 0.35 + (0.65 if action == "jog" else 0.18) * walk_blend + 0.2 * max(0.0, l_arm_pitch)
        r_elbow_bend = 0.35 + (0.65 if action == "jog" else 0.18) * walk_blend + 0.2 * max(0.0, r_arm_pitch)
        l_arm_abduct = 0.08 + 0.04 * abs(arm_swing)
        r_arm_abduct = 0.08 + 0.04 * abs(arm_swing)

        # 动作本身为 pick_up 时，双手伸向下方拾取
        if action == "pick_up":
            env = _window_envelope(u, start=0.38, end=0.76, ramp=0.10)
            l_arm_pitch = (1.0 - env) * l_arm_pitch + env * 0.95
            r_arm_pitch = (1.0 - env) * r_arm_pitch + env * 1.15
            l_elbow_bend = (1.0 - env) * l_elbow_bend + env * 0.25
            r_elbow_bend = (1.0 - env) * r_elbow_bend + env * 0.25

        # 动作本身包含挥手，或反事实 text_edit == wave_right_hand
        wave_env = 0.0
        if action == "wave_walk":
            wave_env = _window_envelope(u, start=0.12, end=0.90, ramp=0.10)
        if iv_kind == "text_edit" and iv_edit == "wave_right_hand":
            wave_env = max(wave_env, _window_envelope(u, start=0.14, end=0.88, ramp=0.11) * iv_strength)

        # 右肩受限干预（反事实：右臂抬举/摆动受限，贴近躯干）
        if iv_kind == "joint_constraint" and iv_joint == "right_shoulder":
            keep = max(0.08, 1.0 - 0.90 * iv_strength)
            r_arm_pitch *= keep
            wave_env *= keep
            r_arm_abduct = 0.03
            r_elbow_bend = 0.55 + 0.35 * iv_strength

        # 反事实 text_edit == carry_box（双手端箱子，下半身保持不变）
        carry_env = 0.0
        if iv_kind == "text_edit" and iv_edit == "carry_box":
            carry_env = _window_envelope(u, start=0.12, end=0.90, ramp=0.12) * iv_strength

        def build_arm(
            sh_pos: np.ndarray,
            pitch: float,
            elbow_bend: float,
            abduct: float,
            side_sign: float,
            wave_w: float,
            carry_w: float,
        ):
            # 标准自然下垂与前摆
            ua = np.array([
                side_sign * UPPER_ARM_LEN * np.sin(abduct),
                -UPPER_ARM_LEN * np.cos(pitch) * np.cos(abduct),
                UPPER_ARM_LEN * np.sin(pitch),
            ])
            fa_pitch = pitch + elbow_bend
            fa = np.array([
                side_sign * FOREARM_LEN * np.sin(abduct) * 0.4,
                -FOREARM_LEN * np.cos(fa_pitch),
                FOREARM_LEN * np.sin(fa_pitch),
            ])

            # 若处于端箱子模式（双臂前伸屈肘）
            if carry_w > 1e-4:
                ua_c = np.array([side_sign * 0.04, -UPPER_ARM_LEN * 0.72, UPPER_ARM_LEN * 0.68])
                fa_c = np.array([-side_sign * 0.06, 0.05, FOREARM_LEN * 0.96])
                ua = (1.0 - carry_w) * ua + carry_w * ua_c
                fa = (1.0 - carry_w) * fa + carry_w * fa_c

            # 若处于右手高举挥手模式
            if wave_w > 1e-4 and side_sign < 0:
                osc = 0.14 * np.sin(2.0 * np.pi * 2.2 * t)
                ua_w = np.array([-0.21, 0.17, 0.11])
                fa_w = np.array([-0.06 + osc, 0.25, 0.06])
                ua = (1.0 - wave_w) * ua + wave_w * ua_w
                fa = (1.0 - wave_w) * fa + wave_w * fa_w

            elbow = to_world(sh_pos, ua)
            wrist = to_world(elbow, fa)
            return elbow, wrist

        l_elbow, l_wrist = build_arm(l_shoulder, l_arm_pitch, l_elbow_bend, l_arm_abduct, +1.0, 0.0, carry_env)
        r_elbow, r_wrist = build_arm(r_shoulder, r_arm_pitch, r_elbow_bend, r_arm_abduct, -1.0, wave_env, carry_env)

        frame_joints = np.stack([
            pelvis, l_hip, r_hip, spine1, l_knee, r_knee, spine2,
            l_ankle, r_ankle, spine3, l_foot, r_foot, neck,
            l_collar, r_collar, head, l_shoulder, r_shoulder,
            l_elbow, r_elbow, l_wrist, r_wrist,
        ], axis=0)

        # 地面贴合：确保最低脚部关节点不低于 y = 0.0
        min_foot_y = min(frame_joints[10, 1], frame_joints[11, 1], frame_joints[7, 1], frame_joints[8, 1])
        frame_joints[:, 1] -= min_foot_y
        joints[i] = frame_joints

    return joints, intervened_joints, obstacle
