"""统一数据协议定义（SMPL / HumanML3D 22 关节兼容）。

所有算法模块（无论是当前 Mock 占位实现，还是后续接入的 PIP/PNP、SMooDi/LoRA-MDM、
DNO/MotionCLR/SALAD）均通过本文件中的数据结构交换信息，确保前端与流水线解耦。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# HumanML3D / SMPL 前 22 个核心人体关节点名称（标准顺序）
JOINT_NAMES: List[str] = [
    "pelvis",          # 0  骨盆（根节点）
    "left_hip",        # 1  左髋
    "right_hip",       # 2  右髋
    "spine1",          # 3  下脊柱
    "left_knee",       # 4  左膝
    "right_knee",      # 5  右膝
    "spine2",          # 6  中脊柱
    "left_ankle",      # 7  左踝
    "right_ankle",     # 8  右踝
    "spine3",          # 9  上脊柱
    "left_foot",       # 10 左脚掌
    "right_foot",      # 11 右脚掌
    "neck",            # 12 颈部
    "left_collar",     # 13 左锁骨
    "right_collar",    # 14 右锁骨
    "head",            # 15 头部
    "left_shoulder",   # 16 左肩
    "right_shoulder",  # 17 右肩
    "left_elbow",      # 18 左肘
    "right_elbow",     # 19 右肘
    "left_wrist",      # 20 左腕
    "right_wrist",     # 21 右腕
]

# 21 条人体骨架连接边 (parent_idx, child_idx)
SKELETON_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 4), (4, 7), (7, 10),         # 左腿
    (0, 2), (2, 5), (5, 8), (8, 11),         # 右腿
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),  # 躯干与头
    (9, 13), (13, 16), (16, 18), (18, 20),   # 左臂
    (9, 14), (14, 17), (17, 19), (19, 21),   # 右臂
]

# 稀疏 6 颗 IMU 标准佩戴部位（对应 TransPose / PIP / PNP / GlobalPose）
IMU_SENSOR_SLOTS: List[str] = [
    "pelvis",
    "head",
    "left_wrist",
    "right_wrist",
    "left_ankle",
    "right_ankle",
]


@dataclass
class IMUSequence:
    """稀疏 6 颗 IMU 传感器原始序列输入。"""

    source_name: str
    fps: int = 60
    sensor_names: List[str] = field(default_factory=lambda: list(IMU_SENSOR_SLOTS))
    # 加速度张量，形状 (T, 6, 3)，单位 m/s^2
    acceleration: Optional[np.ndarray] = None
    # 朝向/欧拉角或旋转矩阵，形状 (T, 6, 3) 或 (T, 6, 3, 3)
    orientation: Optional[np.ndarray] = None
    # 可选附加元信息（如受试者编号、采集备注）
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MotionSequence:
    """统一三维人体运动序列（Y 轴朝上，单位：米）。"""

    fps: int
    # 核心关节三维坐标，形状 (T, 22, 3)
    joint_positions: np.ndarray
    # 可选：SMPL 24 关节轴角参数 (T, 72)，供 PIP/PNP 直接透传
    smpl_poses: Optional[np.ndarray] = None
    # 可选：HumanML3D 263 维标准运动特征 (T, 263)，供 MLD/SMooDi/MDM/DNO 使用
    humanml3d_features: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.joint_positions.shape[0])

    def to_payload(self) -> Dict[str, Any]:
        """转为前端可直接渲染的轻量化 JSON 结构。"""
        rounded = np.round(self.joint_positions, 4).tolist()
        return {
            "fps": self.fps,
            "num_frames": self.num_frames,
            "joint_names": JOINT_NAMES,
            "edges": SKELETON_EDGES,
            "joints": rounded,
            "metadata": self.metadata,
        }


@dataclass
class PersonaProfile:
    """个体运动习惯/风格画像（由 IMU 重建动作或参考风格库提取）。"""

    persona_id: str
    label: str
    description: str
    source_type: str  # "preset" | "imu_upload" | "dataset"
    # 可解释步态与姿态参数（Mock 阶段直接使用；真实模型阶段可存 LoRA 路径或 style_embedding）
    traits: Dict[str, float] = field(default_factory=dict)
    # 预留给 SMooDi / PersonaBooth 的高维风格向量，或 LoRA-MDM 的权重路径
    embedding: Optional[List[float]] = None
    lora_weights_path: Optional[str] = None
    reference_motion: Optional[MotionSequence] = None

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "label": self.label,
            "description": self.description,
            "source_type": self.source_type,
            "traits": self.traits,
            "has_lora_weights": bool(self.lora_weights_path),
            "has_embedding": self.embedding is not None,
        }


# DNO / 扩散优化步数档位预设（兼顾答辩实时预览与精细论文实验）
QUALITY_PRESET_STEPS: Dict[str, int] = {
    "fast": 50,
    "balanced": 150,
    "high": 250,
}


@dataclass
class InterventionSpec:
    """反事实干预条件定义（控制变量：只改变此处指定的 1 个因素）。"""

    # 干预类型：
    # - "joint_constraint": 身体部位受限（如左膝弯曲受限/微跛、右肩抬举受限）
    # - "swap_persona":     换人干预（保持同一动作与节奏，仅替换个体运动习惯）
    # - "text_edit":        局部指令编辑（保持下半身/节奏不变，只改局部动作）
    # - "trajectory_avoid": 环境轨迹避障（保持步态习惯不变，绕开前方障碍物）
    kind: str
    label: str = ""
    target_persona_id: Optional[str] = None
    target_joint: str = "left_knee"
    strength: float = 0.75
    edit_action: str = "wave_right_hand"
    obstacle_x: float = 0.0
    obstacle_z: float = 1.65
    obstacle_radius: float = 0.42
    quality_preset: str = "balanced"
    dno_steps: int = 150


@dataclass
class StageTrace:
    """单阶段流水线执行记录（用于前端展示当前挂载的是 Mock 还是真实模型）。"""

    stage: str
    adapter_name: str
    mode: str  # "mock" | "real"
    latency_ms: float
    note: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "adapter_name": self.adapter_name,
            "mode": self.mode,
            "latency_ms": round(self.latency_ms, 2),
            "note": self.note,
        }


@dataclass
class CounterfactualResult:
    """一次完整反事实推演的输出结果。"""

    prompt: str
    seed: int
    persona: PersonaProfile
    intervention: InterventionSpec
    factual_motion: MotionSequence
    counterfactual_motion: MotionSequence
    intervened_joint_indices: List[int]
    obstacle: Optional[Dict[str, float]]
    metrics: Dict[str, Any]
    pipeline_trace: List[StageTrace]
    engine_mode: str = "zeroshot_cascade"
    routing_decision: Dict[str, Any] = field(default_factory=dict)
    result_id: str = ""

    def to_payload(self) -> Dict[str, Any]:
        return {
            "result_id": self.result_id,
            "engine_mode": self.engine_mode,
            "routing_decision": self.routing_decision,
            "prompt": self.prompt,
            "seed": self.seed,
            "persona": self.persona.to_public_dict(),
            "intervention": {
                "kind": self.intervention.kind,
                "label": self.intervention.label,
                "target_persona_id": self.intervention.target_persona_id,
                "target_joint": self.intervention.target_joint,
                "strength": self.intervention.strength,
                "edit_action": self.intervention.edit_action,
                "obstacle_x": self.intervention.obstacle_x,
                "obstacle_z": self.intervention.obstacle_z,
                "obstacle_radius": self.intervention.obstacle_radius,
                "quality_preset": self.intervention.quality_preset,
                "dno_steps": self.intervention.dno_steps,
            },
            "factual": self.factual_motion.to_payload(),
            "counterfactual": self.counterfactual_motion.to_payload(),
            "intervened_joint_indices": self.intervened_joint_indices,
            "obstacle": self.obstacle,
            "metrics": self.metrics,
            "pipeline_trace": [t.to_dict() for t in self.pipeline_trace],
        }
