"""四个核心算法模块的抽象接口定义（预留插槽）。

后续团队成员接入真实论文模型时，只需新建一个类继承对应的 Base* 抽象基类，
实现规定方法，并在 backend/registry.py 中注册切换即可，无需改动前端与主流水线。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from backend.schemas import (
    IMUSequence,
    InterventionSpec,
    MotionSequence,
    PersonaProfile,
)


class BaseAdapter(ABC):
    """所有算法适配器的公共元信息接口。"""

    name: str = "unnamed_adapter"
    mode: str = "mock"  # 真实模型接入后改为 "real"
    paper_ref: str = ""
    description: str = ""

    def info(self) -> Dict[str, str]:
        return {
            "name": self.name,
            "mode": self.mode,
            "paper_ref": self.paper_ref,
            "description": self.description,
        }


class BaseIMUReconstructor(BaseAdapter):
    """【插槽 1】稀疏 6-IMU 三维人体姿态重建接口。

    推荐接入的论文仓库：
    - PIP (CVPR 2022): github.com/Xinyu-Yi/PIP
    - PNP (SIGGRAPH 2024): github.com/Xinyu-Yi/PNP
    - GlobalPose (SIGGRAPH 2025): github.com/Xinyu-Yi/GlobalPose
    """

    @abstractmethod
    def reconstruct(self, imu_seq: IMUSequence) -> MotionSequence:
        """输入 6 颗 IMU 加速度/朝向序列，输出三维人体运动序列（含 22 关节坐标）。"""


class BaseFormatConverter(BaseAdapter):
    """【插槽 2】动作格式桥接接口（SMPL 60fps <-> HumanML3D 20fps 263维）。

    推荐接入：
    - HumanML3D 标准预处理脚本 (EricGuo5513/HumanML3D)
    """

    @abstractmethod
    def normalize_to_humanml3d(
        self, motion: MotionSequence, target_fps: int = 20
    ) -> MotionSequence:
        """将任意帧率的重建动作重采样到 target_fps，并填充 humanml3d_features。"""

    @abstractmethod
    def features_to_joints(
        self, features: np.ndarray, fps: int = 20
    ) -> MotionSequence:
        """将模型输出的 HumanML3D 263 维特征还原为 (T, 22, 3) 关节坐标供渲染。"""


class BasePersonalizedGenerator(BaseAdapter):
    """【插槽 3】文本引导个性化运动生成接口。

    推荐接入的论文仓库：
    - 方案 A（免为每人重训）：SMooDi (ECCV 2024, github.com/neu-3dvi/SMooDi)
    - 方案 B（轻量 LoRA）：LoRA-MDM (2025, github.com/haimsaw/LoRA-MDM)
    - 备选参考：PersonaBooth (CVPR 2025, github.com/airc-keti-vision/PersonaBooth)
    """

    @abstractmethod
    def extract_persona(
        self,
        reference_motion: MotionSequence,
        persona_id: str,
        label: str,
        description: str = "",
    ) -> PersonaProfile:
        """从 IMU 重建出的参考动作中提取个体风格表征（style embedding 或 LoRA 权重）。"""

    @abstractmethod
    def generate_factual(
        self,
        prompt: str,
        persona: PersonaProfile,
        duration_sec: float = 4.0,
        seed: int = 42,
    ) -> Tuple[MotionSequence, Dict[str, Any]]:
        """根据文本与个体画像生成“事实动作”，并返回底层潜状态（供反事实溯因复用）。"""


class BaseCounterfactualEngine(BaseAdapter):
    """【插槽 4】反事实推理引擎接口（溯因 Abduction -> 干预 Intervention -> 预测 Prediction）。

    推荐接入的论文仓库：
    - DNO (CVPR 2024, github.com/korrawe/Diffusion-Noise-Optimization)
    - MotionCLR (2024, github.com/IDEA-Research/MotionCLR)
    - SALAD (CVPR 2025, github.com/seokhyeonhong/salad)
    - 理论框架：Diff-SCM (2022) / TriC-Motion (2026)
    """

    @abstractmethod
    def abduct(
        self,
        factual_motion: MotionSequence,
        prompt: str,
        persona: PersonaProfile,
        latent_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """第一步（溯因）：从事实动作反演/锁定与本次干预无关的底层噪声、节奏与习惯。"""

    @abstractmethod
    def intervene_and_predict(
        self,
        abducted_state: Dict[str, Any],
        intervention: InterventionSpec,
        available_personas: Dict[str, PersonaProfile],
    ) -> Tuple[MotionSequence, List[int], Optional[Dict[str, float]]]:
        """第二、三步（干预 + 预测）：在锁定状态上仅改动 1 个条件，生成反事实动作。

        返回值:
            counterfactual_motion: 反事实三维运动序列 (T, 22, 3)
            intervened_joint_indices: 本次干预直接影响的核心关节点索引列表（用于前端高亮）
            obstacle: 若为避障干预，返回障碍物坐标与半径；否则返回 None
        """
