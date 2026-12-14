"""【插槽 3 接入模板】基于 SMooDi / LoRA-MDM 的文本引导个性化运动生成。

使用步骤（负责个性化生成的队友）：
1. 复制本文件为 `backend/adapters/smoodi_personalize.py`（或 `lora_mdm_personalize.py`）；
2. 将官方代码（github.com/neu-3dvi/SMooDi 或 github.com/haimsaw/LoRA-MDM）放到 `third_party/`，
   权重放到 `weights/smoodi/`；
3. 补全 `extract_persona()`（提取风格向量或挂载个人 LoRA 路径）与 `generate_factual()`；
4. 注意：调用 `HumanML3DFormatConverter.features_to_joints()` 可直接把模型输出的 (T, 263)
   特征无损还原为前端所需的 (T, 22, 3) 关节坐标；
5. 在 `backend/registry.py` 的 `PERSONALIZE_ADAPTERS` 中登记并切换环境变量测试。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np

from backend.adapters.base import BasePersonalizedGenerator
from backend.adapters.humanml3d_format import recover_from_ric_263
from backend.schemas import MotionSequence, PersonaProfile


class SMooDiPersonalizedGenerator(BasePersonalizedGenerator):
    name = "smoodi_personalized_t2m"
    mode = "real"
    paper_ref = "SMooDi (ECCV 2024) / LoRA-MDM (2025)"
    description = "输入内容文本与 IMU 参考动作风格表征，生成个性化三维人体运动"

    def __init__(self, weights_dir: str = "weights/smoodi", device: str = "cuda") -> None:
        self.weights_dir = Path(weights_dir)
        self.device = device
        self.model = None

    def _load_model(self) -> None:
        """TODO: 加载预训练 MLD + SMooDi Style Adaptor（或 MDM + LoRA）。"""
        raise NotImplementedError("请在此处加载 SMooDi / LoRA-MDM 权重")

    def extract_persona(
        self,
        reference_motion: MotionSequence,
        persona_id: str,
        label: str,
        description: str = "",
    ) -> PersonaProfile:
        """输入已经过插槽 2 规范化的 20fps 参考动作（含 humanml3d_features (T, 263)），提取个体画像。"""
        if self.model is None:
            self._load_model()

        # TODO:
        # - 若使用 SMooDi：用 Style Encoder 对 reference_motion.humanml3d_features 编码得到 style_emb
        # - 若使用 LoRA-MDM：记录该用户的 lora_weights_path
        raise NotImplementedError("请补全风格向量提取或 LoRA 绑定逻辑")

    def generate_factual(
        self,
        prompt: str,
        persona: PersonaProfile,
        duration_sec: float = 4.0,
        seed: int = 42,
    ) -> Tuple[MotionSequence, Dict[str, Any]]:
        """根据文本与个体画像生成事实动作，并务必把初始扩散噪声 z_T 存入 latent_state 返回。"""
        if self.model is None:
            self._load_model()

        # TODO:
        # 1. 固定 torch.manual_seed(seed) 采样初始潜噪声 z_T
        # 2. 结合 prompt 与 persona.embedding 执行去噪，得到 HumanML3D 特征 feat_263 (T, 263)
        # 3. 使用 recover_from_ric_263(feat_263, center_z=True) 得到 (T, 22, 3) 坐标
        # 4. 将 z_T、prompt、persona 等放入 latent_state 返回给插槽 4（反事实引擎）
        _ = recover_from_ric_263
        raise NotImplementedError("请补全个性化生成采样逻辑")
