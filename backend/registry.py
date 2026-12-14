"""算法模块与双模式引擎注册表（统一管理 Mock 占位、真实论文模型与双模式路由预设）。

当前状态：
- 插槽 2 (format) 已默认挂载真实 HumanML3D 263 维格式桥接器 (`humanml3d`)；
- 插槽 1 / 3 / 4 默认以 Mock 兜底（保障零 GPU 开箱即用）；
- 支持双模式互补引擎预设（详见 docs/ARCHITECTURE.md）：
  1. `zeroshot_cascade`（模式 A · 零样本级联）：SMooDi 事实生成/换人 + SALAD/MotionCLR 语义编辑 + DNO 物理反演；
  2. `lora_unified`（模式 B · 精调同底座）：SMooDi 离线冷启动扩增 → LoRA-MDM + DNO 统一 MDM 底座溯因优化。
"""

from __future__ import annotations

import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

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
from backend.adapters.worker_client import (
    RemoteCounterfactualEngine,
    RemoteIMUReconstructor,
    RemotePersonalizedGenerator,
)

AdapterFactory = Callable[[], Any]

IMU_ADAPTERS: Dict[str, AdapterFactory] = {
    "mock": MockIMUReconstructor,
    # 接入模板见 backend/adapters/templates/pip_imu_template.py
    # "pip": PIPReconstructor,
    # "pnp": PNPReconstructor,
    # "globalpose": GlobalPoseReconstructor,
}

FORMAT_ADAPTERS: Dict[str, AdapterFactory] = {
    "humanml3d": HumanML3DFormatConverter,
    "mock": MockFormatConverter,
}

PERSONALIZE_ADAPTERS: Dict[str, AdapterFactory] = {
    "mock": MockPersonalizedGenerator,
    # 模式 A 模板见 backend/adapters/templates/smoodi_personalize_template.py
    # "smoodi": SMooDiPersonalizedGenerator,
    # 模式 B 模板见 backend/adapters/templates/lora_mdm_personalize_template.py
    # "lora_mdm": LoRAMDMPersonalizedGenerator,
    # "personabooth": PersonaBoothGenerator,
}

COUNTERFACTUAL_ADAPTERS: Dict[str, AdapterFactory] = {
    "mock": MockCounterfactualEngine,
    # 接入模板见 backend/adapters/templates/dno_counterfactual_template.py
    # "dno": DNOCounterfactualEngine,
    # "smoodi_cf": SMooDiSwapCounterfactualEngine,
    # "salad": SALADEngine,
    # "motionclr": MotionCLREngine,
}


def register_remote_workers_from_env() -> Dict[str, str]:
    """根据环境变量自动挂载隔离 conda 环境中的远程模型 Worker。"""
    mounted: Dict[str, str] = {}

    imu_url = os.environ.get("KINE_WORKER_IMU_URL", "").strip()
    if imu_url:
        IMU_ADAPTERS["pip"] = lambda url=imu_url: RemoteIMUReconstructor(
            url, adapter_name="pip_worker", paper_ref="PIP / PNP (Isolated Worker)"
        )
        mounted["imu"] = imu_url

    smoodi_url = os.environ.get("KINE_WORKER_SMOODI_URL", "").strip()
    if smoodi_url:
        PERSONALIZE_ADAPTERS["smoodi"] = lambda url=smoodi_url: RemotePersonalizedGenerator(
            url, adapter_name="smoodi_worker", paper_ref="SMooDi (ECCV 2024 · Worker)"
        )
        COUNTERFACTUAL_ADAPTERS["smoodi_cf"] = lambda url=smoodi_url: RemoteCounterfactualEngine(
            url, adapter_name="smoodi_cf_worker", paper_ref="SMooDi Swap (Worker)"
        )
        mounted["smoodi"] = smoodi_url

    lora_url = os.environ.get("KINE_WORKER_LORA_URL", "").strip()
    if lora_url:
        PERSONALIZE_ADAPTERS["lora_mdm"] = lambda url=lora_url: RemotePersonalizedGenerator(
            url, adapter_name="lora_mdm_worker", paper_ref="LoRA-MDM (2025 · Worker)"
        )
        mounted["lora_mdm"] = lora_url

    dno_url = os.environ.get("KINE_WORKER_DNO_URL", "").strip()
    if dno_url:
        COUNTERFACTUAL_ADAPTERS["dno"] = lambda url=dno_url: RemoteCounterfactualEngine(
            url, adapter_name="dno_worker", paper_ref="DNO (CVPR 2024 · Worker)"
        )
        mounted["dno"] = dno_url

    salad_url = os.environ.get("KINE_WORKER_SALAD_URL", "").strip()
    if salad_url:
        COUNTERFACTUAL_ADAPTERS["salad"] = lambda url=salad_url: RemoteCounterfactualEngine(
            url, adapter_name="salad_worker", paper_ref="SALAD (CVPR 2025 · Worker)"
        )
        mounted["salad"] = salad_url

    return mounted


def _adapter_runtime_mode(factory: AdapterFactory) -> str:
    mode = getattr(factory, "mode", None)
    if isinstance(mode, str):
        return mode
    # 由环境变量挂载的远程 Worker 工厂函数统一视为 real 模式
    return "real"


register_remote_workers_from_env()

# 双模式互补引擎预设（详见 docs/ARCHITECTURE.md）
ENGINE_MODES: Dict[str, Dict[str, Any]] = {
    "zeroshot_cascade": {
        "mode_id": "zeroshot_cascade",
        "label": "模式 A · 零样本级联",
        "short_label": "零样本级联 (A)",
        "backbone": "MLD (SMooDi) + MDM (DNO)",
        "cold_start": "零样本免训练（单段 6-IMU 秒级建档）",
        "description": "SMooDi 负责零样本个性化事实生成与换人，按干预类型自动路由至 SMooDi / SALAD / DNO",
        "personalize_target": "smoodi",
        "counterfactual_routes": {
            "swap_persona": {
                "target": "smoodi_cf",
                "fallback_targets": ["salad", "motionclr", "dno"],
                "strategy": "SMooDi 锁定潜噪声 z_T，仅替换目标个体风格向量",
            },
            "text_edit": {
                "target": "salad",
                "fallback_targets": ["motionclr", "dno"],
                "strategy": "SALAD / MotionCLR 局部注意力语义编辑（保留下肢与节奏）",
            },
            "joint_constraint": {
                "target": "dno",
                "fallback_targets": [],
                "strategy": "SMooDi 输出 263 维 → DNO 保真项 + 关节受限 Loss 反演优化",
            },
            "trajectory_avoid": {
                "target": "dno",
                "fallback_targets": [],
                "strategy": "SMooDi 输出 263 维 → DNO 保真项 + 障碍排斥 Loss 反演优化",
            },
        },
    },
    "lora_unified": {
        "mode_id": "lora_unified",
        "label": "模式 B · 精调同底座",
        "short_label": "精调同底座 (B)",
        "backbone": "MDM (LoRA-MDM + DNO 单底座)",
        "cold_start": "离线 SMooDi 伪样本扩增 + 轻量 LoRA 微调",
        "description": "离线借助 SMooDi 扩增少样本并微调个人 LoRA，在线全程由 LoRA-MDM + DNO 同底座溯因优化",
        "personalize_target": "lora_mdm",
        "counterfactual_routes": {
            "swap_persona": {
                "target": "dno",
                "fallback_targets": [],
                "strategy": "固定 MDM 初始噪声 z_T，切换目标受试者 LoRA 权重",
            },
            "text_edit": {
                "target": "dno",
                "fallback_targets": [],
                "strategy": "LoRA-MDM + DNO 局部身体掩码噪声优化",
            },
            "joint_constraint": {
                "target": "dno",
                "fallback_targets": [],
                "strategy": "LoRA-MDM + DNO 同底座关节角度/位置受限优化（无跨模型漂移）",
            },
            "trajectory_avoid": {
                "target": "dno",
                "fallback_targets": [],
                "strategy": "LoRA-MDM + DNO 同底座障碍物排斥轨迹优化（无跨模型漂移）",
            },
        },
    },
}

DEFAULT_ENGINE_MODE = os.environ.get("KINE_ENGINE_MODE", "zeroshot_cascade")
if DEFAULT_ENGINE_MODE not in ENGINE_MODES:
    DEFAULT_ENGINE_MODE = "zeroshot_cascade"


def resolve_adapter_key(
    registry: Dict[str, AdapterFactory],
    preferred_keys: List[str],
    env_override: Optional[str] = None,
    fallback: str = "mock",
) -> Tuple[str, bool, str]:
    """按优先级解析已注册适配器，未注册时平滑回退至 mock。

    返回:
        (resolved_key, fallback_to_mock, target_key)
    """
    override = (env_override or "").strip()
    if override and override in registry:
        return override, False, override

    target = preferred_keys[0] if preferred_keys else fallback
    for key in preferred_keys:
        if key and key in registry:
            return key, False, target

    return fallback, target != fallback, target


def get_mode_spec(mode_id: Optional[str]) -> Dict[str, Any]:
    """获取指定模式配置；若未知则回退至默认模式。"""
    if mode_id and mode_id in ENGINE_MODES:
        return ENGINE_MODES[mode_id]
    return ENGINE_MODES[DEFAULT_ENGINE_MODE]


def list_engine_modes_status() -> List[Dict[str, Any]]:
    """汇总双模式预设及其当前真实适配器就绪度（供 /api/status 与前端展示）。"""
    env_per = os.environ.get("IMU_ADAPTER_PERSONALIZE", "").strip()
    env_cf = os.environ.get("IMU_ADAPTER_COUNTERFACTUAL", "").strip()

    items: List[Dict[str, Any]] = []
    for mode_id, spec in ENGINE_MODES.items():
        per_key, per_fb, per_target = resolve_adapter_key(
            PERSONALIZE_ADAPTERS,
            [spec["personalize_target"]],
            env_override=env_per,
        )
        routes_info: Dict[str, Dict[str, Any]] = {}
        real_route_count = 0
        for iv_kind, r in spec["counterfactual_routes"].items():
            candidates = [r["target"], *r.get("fallback_targets", [])]
            cf_key, cf_fb, cf_target = resolve_adapter_key(
                COUNTERFACTUAL_ADAPTERS,
                candidates,
                env_override=env_cf,
            )
            is_real = _adapter_runtime_mode(COUNTERFACTUAL_ADAPTERS[cf_key]) == "real"
            if is_real:
                real_route_count += 1
            routes_info[iv_kind] = {
                "target": cf_target,
                "resolved": cf_key,
                "fallback_to_mock": cf_fb,
                "strategy": r["strategy"],
                "runtime_mode": _adapter_runtime_mode(COUNTERFACTUAL_ADAPTERS[cf_key]),
            }

        per_is_real = _adapter_runtime_mode(PERSONALIZE_ADAPTERS[per_key]) == "real"
        total_routes = len(routes_info)
        if per_is_real and real_route_count == total_routes:
            readiness = "real_full"
        elif per_is_real or real_route_count > 0:
            readiness = "real_partial"
        else:
            readiness = "mock_fallback"

        items.append({
            "mode_id": mode_id,
            "label": spec["label"],
            "short_label": spec["short_label"],
            "backbone": spec["backbone"],
            "cold_start": spec["cold_start"],
            "description": spec["description"],
            "readiness": readiness,
            "personalize": {
                "target": per_target,
                "resolved": per_key,
                "fallback_to_mock": per_fb,
                "runtime_mode": _adapter_runtime_mode(PERSONALIZE_ADAPTERS[per_key]),
            },
            "routes": routes_info,
        })
    return items


def build_adapters(mode_id: Optional[str] = None) -> dict:
    """按默认或指定模式实例化四个阶段的适配器对象（向后兼容旧调用）。"""
    spec = get_mode_spec(mode_id)
    imu_default = "pip" if "pip" in IMU_ADAPTERS else "mock"
    imu_key, _, _ = resolve_adapter_key(
        IMU_ADAPTERS,
        [os.environ.get("IMU_ADAPTER_IMU", imu_default)],
    )
    fmt_key, _, _ = resolve_adapter_key(
        FORMAT_ADAPTERS,
        [os.environ.get("IMU_ADAPTER_FORMAT", "humanml3d")],
        fallback="humanml3d",
    )
    per_key, _, _ = resolve_adapter_key(
        PERSONALIZE_ADAPTERS,
        [spec["personalize_target"]],
        env_override=os.environ.get("IMU_ADAPTER_PERSONALIZE", ""),
    )
    default_route = spec["counterfactual_routes"]["joint_constraint"]
    cf_key, _, _ = resolve_adapter_key(
        COUNTERFACTUAL_ADAPTERS,
        [default_route["target"], *default_route.get("fallback_targets", [])],
        env_override=os.environ.get("IMU_ADAPTER_COUNTERFACTUAL", ""),
    )

    return {
        "imu": IMU_ADAPTERS[imu_key](),
        "format": FORMAT_ADAPTERS[fmt_key](),
        "personalize": PERSONALIZE_ADAPTERS[per_key](),
        "counterfactual": COUNTERFACTUAL_ADAPTERS[cf_key](),
    }
