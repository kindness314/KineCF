"""【插槽 3 · Mock 占位实现】文本引导个性化运动生成适配器。

后续接入真实模型（SMooDi / LoRA-MDM / PersonaBooth）时的替换方式：
1. extract_persona():
   - 若用 SMooDi：用 Style Encoder 对 reference_motion 提取 style_embedding 并存入 PersonaProfile.embedding；
   - 若用 LoRA-MDM：触发/加载该用户的轻量 LoRA 权重路径存入 PersonaProfile.lora_weights_path。
2. generate_factual():
   - 调用扩散模型采样生成动作，同时把初始高斯噪声 z_T 或 DDIM 反演潜变量放进 latent_state 返回，
     供下一个模块（反事实引擎）实现控制变量。
"""

from __future__ import annotations

from typing import Any, Dict, Tuple
import numpy as np

from backend.adapters.base import BasePersonalizedGenerator
from backend.adapters.kinematics import infer_action_type, synthesize_motion
from backend.schemas import MotionSequence, PersonaProfile


class MockPersonalizedGenerator(BasePersonalizedGenerator):
    name = "mock_personalized_t2m"
    mode = "mock"
    paper_ref = "预留给 SMooDi (ECCV 2024) / LoRA-MDM (2025) / PersonaBooth (CVPR 2025)"
    description = "基于文本意图与个体步态画像参数生成个性化事实动作，并保留确定性潜状态"

    def extract_persona(
        self,
        reference_motion: MotionSequence,
        persona_id: str,
        label: str,
        description: str = "",
    ) -> PersonaProfile:
        traits = dict(reference_motion.metadata.get("estimated_traits", {}))
        if not traits:
            # 若参考动作未附带估计参数，则直接从关节序列计算基本运动统计特征
            joints = reference_motion.joint_positions
            pelvis_disp = float(np.linalg.norm(joints[-1, 0, [0, 2]] - joints[0, 0, [0, 2]]))
            duration = max(reference_motion.num_frames / max(reference_motion.fps, 1), 0.5)
            speed = pelvis_disp / duration
            spine_vec = np.mean(joints[:, 9, :] - joints[:, 0, :], axis=0)
            lean = float(np.arctan2(abs(spine_vec[2]), max(abs(spine_vec[1]), 1e-4)))
            traits = {
                "cadence": round(float(np.clip(0.8 + speed * 0.28, 0.75, 1.4)), 3),
                "stride_scale": round(float(np.clip(0.85 + speed * 0.2, 0.8, 1.3)), 3),
                "torso_lean": round(float(np.clip(lean, 0.0, 0.3)), 3),
                "arm_swing": 0.60,
                "lateral_sway": 0.032,
                "shoulder_hunch": 0.0,
            }

        # 生成一个确定性的 16 维占位 style embedding，演示接口数据结构
        emb = [
            round(float(traits.get("cadence", 1.0)), 4),
            round(float(traits.get("stride_scale", 1.0)), 4),
            round(float(traits.get("torso_lean", 0.06)), 4),
            round(float(traits.get("arm_swing", 0.55)), 4),
            round(float(traits.get("lateral_sway", 0.03)), 4),
            round(float(traits.get("shoulder_hunch", 0.0)), 4),
        ]

        return PersonaProfile(
            persona_id=persona_id,
            label=label,
            description=description or f"由 IMU 参考序列（{reference_motion.num_frames} 帧）提取的个体动作画像",
            source_type="imu_upload",
            traits=traits,
            embedding=emb,
            reference_motion=reference_motion,
        )

    def generate_factual(
        self,
        prompt: str,
        persona: PersonaProfile,
        duration_sec: float = 4.0,
        seed: int = 42,
    ) -> Tuple[MotionSequence, Dict[str, Any]]:
        fps = 20
        joints, _, _ = synthesize_motion(
            prompt=prompt,
            traits=persona.traits,
            duration_sec=duration_sec,
            fps=fps,
            seed=seed,
            intervention=None,
        )
        motion = MotionSequence(
            fps=fps,
            joint_positions=joints,
            metadata={
                "prompt": prompt,
                "parsed_action": infer_action_type(prompt),
                "persona_id": persona.persona_id,
                "seed": seed,
                "generator": self.name,
            },
        )
        # 潜状态打包：未来真实模型里这里存放扩散噪声 z_T、attention map 或 DDIM 轨迹
        latent_state = {
            "prompt": prompt,
            "duration_sec": duration_sec,
            "fps": fps,
            "seed": seed,
            "persona": persona,
            "latent_noise_shape": [1, motion.num_frames, 263],
        }
        return motion, latent_state
