"""【插槽 4 接入模板】基于 DNO / MotionCLR / SALAD 的反事实推理与编辑引擎。

使用步骤（负责反事实推理的队友）：
1. 复制本文件为 `backend/adapters/dno_counterfactual.py`（或 `salad_counterfactual.py`）；
2. 实现反事实三步法：
   - `abduct()`：从事实动作/潜状态锁定与本次干预无关的扩散初始噪声 z_T（DDIM Inversion）或注意力键值；
   - `intervene_and_predict()`：仅针对 `intervention.kind` 施加单变量干预（目标关节约束 loss、
     局部词注意力替换、目标风格替换或轨迹避障约束），输出反事实 MotionSequence；
3. 在 `backend/registry.py` 的 `COUNTERFACTUAL_ADAPTERS` 中登记并测试。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from backend.adapters.base import BaseCounterfactualEngine
from backend.schemas import InterventionSpec, MotionSequence, PersonaProfile


class DNOCounterfactualEngine(BaseCounterfactualEngine):
    name = "dno_counterfactual"
    mode = "real"
    paper_ref = "DNO (CVPR 2024) / MotionCLR (2024) / SALAD (CVPR 2025)"
    description = "通过 DDIM 溯因反演与扩散噪声/注意力单变量干预生成反事实对照动作"

    def __init__(self, weights_dir: str = "weights/mdm", device: str = "cuda") -> None:
        self.weights_dir = weights_dir
        self.device = device
        self.model = None

    def abduct(
        self,
        factual_motion: MotionSequence,
        prompt: str,
        persona: PersonaProfile,
        latent_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """第一步（溯因 Abduction）：锁定初始噪声 z_T 或执行 DDIM Inversion。"""
        # TODO: 若 latent_state 中已有 z_T 可直接复用；否则对 factual_motion.humanml3d_features 做 DDIM 反演
        return {
            "prompt": prompt,
            "persona": persona,
            "latent_state": latent_state,
            "factual_features": factual_motion.humanml3d_features,
        }

    def intervene_and_predict(
        self,
        abducted_state: Dict[str, Any],
        intervention: InterventionSpec,
        available_personas: Dict[str, PersonaProfile],
    ) -> Tuple[MotionSequence, List[int], Optional[Dict[str, float]]]:
        """第二、三步（干预 Intervention + 预测 Prediction）。

        根据 intervention.kind 分派：
        - "joint_constraint": 构造受限关节角度/位置 loss，优化 z_T
        - "trajectory_avoid": 构造障碍物排斥距离 loss，优化根轨迹
        - "text_edit":        替换局部动作词并固定无关部位掩码/注意力
        - "swap_persona":     固定 z_T 与 prompt，仅替换目标 persona 的风格表征
        """
        raise NotImplementedError("请补全反事实干预与预测推理逻辑")
