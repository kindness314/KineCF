"""算法模块注册表（统一在此处切换 Mock 占位实现与真实论文模型）。

当前状态：
- 插槽 2 (format) 已默认挂载真实 HumanML3D 263 维格式桥接器 (`humanml3d`)；
- 插槽 1 / 3 / 4 默认挂载 Mock 占位实现，团队成员可参照 `backend/adapters/templates/`
  中的模板文件编写各自真实模型后，在此登记并用环境变量一键切换。
"""

from __future__ import annotations

import os
from typing import Dict, Type

from backend.adapters.base import (
    BaseCounterfactualEngine,
    BaseFormatConverter,
    BaseIMUReconstructor,
    BasePersonalizedGenerator,
)
from backend.adapters.humanml3d_format import HumanML3DFormatConverter
from backend.adapters.mock_counterfactual import MockCounterfactualEngine
from backend.adapters.mock_format import MockFormatConverter
from backend.adapters.mock_imu import MockIMUReconstructor
from backend.adapters.mock_personalize import MockPersonalizedGenerator

IMU_ADAPTERS: Dict[str, Type[BaseIMUReconstructor]] = {
    "mock": MockIMUReconstructor,
    # 接入模板见 backend/adapters/templates/pip_imu_template.py
    # "pip": PIPReconstructor,
    # "pnp": PNPReconstructor,
    # "globalpose": GlobalPoseReconstructor,
}

FORMAT_ADAPTERS: Dict[str, Type[BaseFormatConverter]] = {
    "humanml3d": HumanML3DFormatConverter,
    "mock": MockFormatConverter,
}

PERSONALIZE_ADAPTERS: Dict[str, Type[BasePersonalizedGenerator]] = {
    "mock": MockPersonalizedGenerator,
    # 接入模板见 backend/adapters/templates/smoodi_personalize_template.py
    # "smoodi": SMooDiGenerator,
    # "lora_mdm": LoRAMDMGenerator,
    # "personabooth": PersonaBoothGenerator,
}

COUNTERFACTUAL_ADAPTERS: Dict[str, Type[BaseCounterfactualEngine]] = {
    "mock": MockCounterfactualEngine,
    # 接入模板见 backend/adapters/templates/dno_counterfactual_template.py
    # "dno": DNOCounterfactualEngine,
    # "motionclr": MotionCLREngine,
    # "salad": SALADEngine,
}

DEFAULT_SLOTS = {
    "imu": os.environ.get("IMU_ADAPTER_IMU", "mock"),
    "format": os.environ.get("IMU_ADAPTER_FORMAT", "humanml3d"),
    "personalize": os.environ.get("IMU_ADAPTER_PERSONALIZE", "mock"),
    "counterfactual": os.environ.get("IMU_ADAPTER_COUNTERFACTUAL", "mock"),
}


def build_adapters() -> dict:
    """按注册表配置实例化四个阶段的适配器对象。"""
    imu_key = DEFAULT_SLOTS["imu"]
    fmt_key = DEFAULT_SLOTS["format"]
    per_key = DEFAULT_SLOTS["personalize"]
    cf_key = DEFAULT_SLOTS["counterfactual"]

    return {
        "imu": IMU_ADAPTERS[imu_key](),
        "format": FORMAT_ADAPTERS[fmt_key](),
        "personalize": PERSONALIZE_ADAPTERS[per_key](),
        "counterfactual": COUNTERFACTUAL_ADAPTERS[cf_key](),
    }
