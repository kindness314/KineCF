"""【插槽 4 · Mock 占位实现】反事实推理引擎适配器（溯因 -> 干预 -> 预测）。

后续接入真实模型（DNO / MotionCLR / SALAD / Diff-SCM）时的替换方式：
- abduct(): 使用 DDIM Inversion 将事实动作反演回初始噪声 z_T（锁定无关背景特征）；
- intervene_and_predict():
  * 若用 DNO：定义对应约束的 differentiable loss，在预训练 MDM/LoRA 上优化 z_T 生成反事实动作；
  * 若用 MotionCLR / SALAD：保持自注意力/交叉注意力键值为原序列，仅替换被干预词或目标风格；
  * 若用 SMooDi 换人干预：固定同一 z_T 与文本，只替换 style_embedding 重新去噪。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from backend.adapters.base import BaseCounterfactualEngine
from backend.adapters.kinematics import synthesize_motion
from backend.schemas import InterventionSpec, MotionSequence, PersonaProfile


class MockCounterfactualEngine(BaseCounterfactualEngine):
    name = "mock_counterfactual_engine"
    mode = "mock"
    paper_ref = "预留给 DNO (CVPR 2024) / MotionCLR (2024) / SALAD (CVPR 2025) / Diff-SCM"
    description = "执行三步反事实流程：锁定原相位/噪声与个体底色，仅对单一指定变量施加控制变量干预"

    def abduct(
        self,
        factual_motion: MotionSequence,
        prompt: str,
        persona: PersonaProfile,
        latent_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        # 锁定除干预变量外的全部背景状态（种子、相位、原文本、原画像、时长）
        return {
            "abducted": True,
            "prompt": prompt,
            "persona": persona,
            "seed": int(latent_state.get("seed", 42)),
            "duration_sec": float(latent_state.get("duration_sec", 4.0)),
            "fps": int(latent_state.get("fps", factual_motion.fps)),
            "factual_frames": factual_motion.num_frames,
        }

    def intervene_and_predict(
        self,
        abducted_state: Dict[str, Any],
        intervention: InterventionSpec,
        available_personas: Dict[str, PersonaProfile],
    ) -> Tuple[MotionSequence, List[int], Optional[Dict[str, float]]]:
        base_persona: PersonaProfile = abducted_state["persona"]
        active_traits = dict(base_persona.traits)
        applied_persona_id = base_persona.persona_id

        # 换人干预：锁定动作、节奏种子、朝向，只替换个体风格参数
        if intervention.kind == "swap_persona" and intervention.target_persona_id:
            target = available_personas.get(intervention.target_persona_id)
            if target is not None:
                active_traits = dict(target.traits)
                applied_persona_id = target.persona_id

        iv_dict = {
            "kind": intervention.kind,
            "target_joint": intervention.target_joint,
            "strength": intervention.strength,
            "edit_action": intervention.edit_action,
            "obstacle_x": intervention.obstacle_x,
            "obstacle_z": intervention.obstacle_z,
            "obstacle_radius": intervention.obstacle_radius,
        }

        joints, intervened_indices, obstacle = synthesize_motion(
            prompt=abducted_state["prompt"],
            traits=active_traits,
            duration_sec=abducted_state["duration_sec"],
            fps=abducted_state["fps"],
            seed=abducted_state["seed"],
            intervention=iv_dict,
        )

        cf_motion = MotionSequence(
            fps=abducted_state["fps"],
            joint_positions=joints,
            metadata={
                "prompt": abducted_state["prompt"],
                "persona_id": applied_persona_id,
                "intervention_kind": intervention.kind,
                "seed": abducted_state["seed"],
                "engine": self.name,
            },
        )
        return cf_motion, intervened_indices, obstacle
