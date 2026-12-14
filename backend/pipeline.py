"""核心业务流水线编排器。

串联四大插槽：
1. 稀疏 IMU 重建 (BaseIMUReconstructor)
2. SMPL <-> HumanML3D 格式桥接 (BaseFormatConverter)
3. 文本引导个性化生成 (BasePersonalizedGenerator)
4. 反事实推理引擎：溯因 -> 干预 -> 预测 (BaseCounterfactualEngine)
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from backend.adapters.base import BaseCounterfactualEngine, BasePersonalizedGenerator
from backend.adapters.humanml3d_format import load_motion_from_numpy_bytes
from backend.imu_calibration import parse_imu_bytes
from backend.metrics import compute_counterfactual_metrics
from backend.registry import (
    COUNTERFACTUAL_ADAPTERS,
    DEFAULT_ENGINE_MODE,
    ENGINE_MODES,
    PERSONALIZE_ADAPTERS,
    build_adapters,
    get_mode_spec,
    list_engine_modes_status,
    resolve_adapter_key,
)
from backend.schemas import (
    CounterfactualResult,
    IMUSequence,
    InterventionSpec,
    MotionSequence,
    PersonaProfile,
    QUALITY_PRESET_STEPS,
    StageTrace,
)


class MotionCounterfactualPipeline:
    """全链路编排器：前端 API 只与本类交互，不直接耦合具体算法模型。"""

    def __init__(
        self,
        sample_imu_dir: Optional[Path] = None,
        sample_motion_dir: Optional[Path] = None,
        engine_mode: Optional[str] = None,
    ) -> None:
        self.active_mode: str = (
            engine_mode if engine_mode in ENGINE_MODES else DEFAULT_ENGINE_MODE
        )
        adapters = build_adapters(self.active_mode)
        self.imu_reconstructor = adapters["imu"]
        self.format_converter = adapters["format"]
        self.personalized_generator = adapters["personalize"]
        self.counterfactual_engine = adapters["counterfactual"]
        self._lock = threading.RLock()
        self._personalize_cache: Dict[str, BasePersonalizedGenerator] = {}
        self._counterfactual_cache: Dict[str, BaseCounterfactualEngine] = {}
        self._result_cache: Dict[str, CounterfactualResult] = {}
        self._result_store: Dict[str, CounterfactualResult] = {}
        self._cache_enabled: bool = os.environ.get("KINE_CACHE_ENABLED", "1") != "0"
        self._last_result: Optional[CounterfactualResult] = None
        self._sync_default_adapters()

        self.sample_imu_dir = sample_imu_dir
        self.sample_motion_dir = sample_motion_dir

        self.personas: Dict[str, PersonaProfile] = {}
        self._init_preset_personas()

    def _get_personalize_adapter(
        self, mode_id: str
    ) -> Tuple[BasePersonalizedGenerator, str, bool, str]:
        spec = get_mode_spec(mode_id)
        key, fallback, target = resolve_adapter_key(
            PERSONALIZE_ADAPTERS,
            [spec["personalize_target"]],
            env_override=os.environ.get("IMU_ADAPTER_PERSONALIZE", ""),
        )
        if key not in self._personalize_cache:
            self._personalize_cache[key] = PERSONALIZE_ADAPTERS[key]()
        return self._personalize_cache[key], key, fallback, target

    def _get_counterfactual_adapter(
        self, mode_id: str, intervention_kind: str
    ) -> Tuple[BaseCounterfactualEngine, str, bool, str, str]:
        spec = get_mode_spec(mode_id)
        routes = spec["counterfactual_routes"]
        route = routes.get(intervention_kind) or routes["joint_constraint"]
        candidates = [route["target"], *route.get("fallback_targets", [])]
        key, fallback, target = resolve_adapter_key(
            COUNTERFACTUAL_ADAPTERS,
            candidates,
            env_override=os.environ.get("IMU_ADAPTER_COUNTERFACTUAL", ""),
        )
        if key not in self._counterfactual_cache:
            self._counterfactual_cache[key] = COUNTERFACTUAL_ADAPTERS[key]()
        return self._counterfactual_cache[key], key, fallback, target, route["strategy"]

    def _sync_default_adapters(self) -> None:
        per_adapter, _, _, _ = self._get_personalize_adapter(self.active_mode)
        cf_adapter, _, _, _, _ = self._get_counterfactual_adapter(
            self.active_mode, "joint_constraint"
        )
        self.personalized_generator = per_adapter
        self.counterfactual_engine = cf_adapter

    def set_engine_mode(self, mode_id: str) -> Dict[str, Any]:
        """切换当前默认推理模式（zeroshot_cascade / lora_unified）。"""
        if mode_id not in ENGINE_MODES:
            valid = ", ".join(ENGINE_MODES.keys())
            raise ValueError(f"未知推理模式: {mode_id}，可选值: {valid}")
        with self._lock:
            self.active_mode = mode_id
            self._sync_default_adapters()
            return self.get_system_status()

    def _init_preset_personas(self) -> None:
        """初始化 3 组预设受试者步态画像（无硬件时可直接演示换人反事实）。"""
        presets = [
            PersonaProfile(
                persona_id="subject_a",
                label="受试者 A · 稳健直立",
                description="步频均衡、脊柱挺直、自然对称摆臂（基准参考）",
                source_type="preset",
                traits={
                    "cadence": 1.04,
                    "stride_scale": 1.00,
                    "torso_lean": 0.04,
                    "arm_swing": 0.54,
                    "lateral_sway": 0.028,
                    "shoulder_hunch": 0.0,
                },
                embedding=[1.04, 1.00, 0.04, 0.54, 0.028, 0.0],
            ),
            PersonaProfile(
                persona_id="subject_b",
                label="受试者 B · 前倾快步",
                description="上身略微前倾含胸、步频偏快、摆臂幅度明显增大",
                source_type="preset",
                traits={
                    "cadence": 1.32,
                    "stride_scale": 0.90,
                    "torso_lean": 0.25,
                    "arm_swing": 0.92,
                    "lateral_sway": 0.036,
                    "shoulder_hunch": 0.65,
                },
                embedding=[1.32, 0.90, 0.25, 0.92, 0.036, 0.65],
            ),
            PersonaProfile(
                persona_id="subject_c",
                label="受试者 C · 缓步大跨",
                description="步频舒缓、步幅拉长、左右重心摆动更大、摆臂放松",
                source_type="preset",
                traits={
                    "cadence": 0.78,
                    "stride_scale": 1.24,
                    "torso_lean": -0.02,
                    "arm_swing": 0.34,
                    "lateral_sway": 0.058,
                    "shoulder_hunch": -0.1,
                },
                embedding=[0.78, 1.24, -0.02, 0.34, 0.058, -0.1],
            ),
        ]
        for p in presets:
            self.personas[p.persona_id] = p

    def get_system_status(self) -> Dict[str, Any]:
        """返回四个算法插槽的挂载状态，供前端展示架构契约与替换状态。"""
        sample_files: List[str] = []
        if self.sample_imu_dir and self.sample_imu_dir.exists():
            sample_files = sorted(
                p.name for p in self.sample_imu_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".csv", ".json", ".npz"}
            )
        sample_motions: List[str] = []
        if self.sample_motion_dir and self.sample_motion_dir.exists():
            sample_motions = sorted(
                p.name for p in self.sample_motion_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".npy", ".npz"}
            )

        with self._lock:
            return {
                "active_mode": self.active_mode,
                "engine_modes": list_engine_modes_status(),
                "quality_presets": QUALITY_PRESET_STEPS,
                "cache_enabled": self._cache_enabled,
                "cache_entries": len(self._result_cache),
                "slots": [
                    {"slot_id": "01_imu", "title": "稀疏 IMU 姿态重建", **self.imu_reconstructor.info()},
                    {"slot_id": "02_format", "title": "SMPL / HumanML3D 桥接", **self.format_converter.info()},
                    {"slot_id": "03_personalize", "title": "文本引导个性化生成", **self.personalized_generator.info()},
                    {"slot_id": "04_counterfactual", "title": "反事实推理与编辑引擎", **self.counterfactual_engine.info()},
                ],
                "personas": [p.to_public_dict() for p in self.personas.values()],
                "sample_imu_files": sample_files,
                "sample_motion_files": sample_motions,
            }

    def ingest_imu_file(
        self,
        filename: str,
        raw_bytes: bytes,
        label: Optional[str] = None,
        apply_tpose_calib: bool = False,
    ) -> Dict[str, Any]:
        """接收上传的 IMU 文件（CSV / JSON / NPZ），跑通【标定解析 -> 插槽 1 -> 插槽 2 -> 插槽 3 画像提取】。"""
        imu_seq = parse_imu_bytes(
            filename=filename,
            raw_bytes=raw_bytes,
            apply_tpose_calib=apply_tpose_calib,
        )
        traces: List[StageTrace] = []

        t0 = time.perf_counter()
        raw_motion = self.imu_reconstructor.reconstruct(imu_seq)
        calib_tag = " + T-pose 标定" if apply_tpose_calib else ""
        fmt_tag = imu_seq.metadata.get("raw_format", "imu")
        traces.append(StageTrace(
            stage="01_imu_reconstruct",
            adapter_name=self.imu_reconstructor.name,
            mode=self.imu_reconstructor.mode,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            note=f"解析 {filename} ({fmt_tag}{calib_tag}) -> 重建 {raw_motion.num_frames} 帧 @ {raw_motion.fps}fps",
        ))

        t1 = time.perf_counter()
        norm_motion = self.format_converter.normalize_to_humanml3d(raw_motion, target_fps=20)
        traces.append(StageTrace(
            stage="02_format_bridge",
            adapter_name=self.format_converter.name,
            mode=self.format_converter.mode,
            latency_ms=(time.perf_counter() - t1) * 1000.0,
            note=f"对齐至 HumanML3D 格式 ({norm_motion.num_frames} 帧 @ {norm_motion.fps}fps)",
        ))

        t2 = time.perf_counter()
        with self._lock:
            per_adapter = self.personalized_generator
            pid = f"imu_{uuid.uuid4().hex[:8]}"
        clean_label = (label or Path(filename).stem).strip() or pid
        profile = per_adapter.extract_persona(
            reference_motion=norm_motion,
            persona_id=pid,
            label=f"IMU 导入 · {clean_label}",
            description=f"来自传感器文件 {filename} 的重建参考动作",
        )
        with self._lock:
            self.personas[pid] = profile
        traces.append(StageTrace(
            stage="03_persona_extract",
            adapter_name=per_adapter.name,
            mode=per_adapter.mode,
            latency_ms=(time.perf_counter() - t2) * 1000.0,
            note=f"已注册个体画像 {pid}",
        ))

        return {
            "persona": profile.to_public_dict(),
            "reconstructed_preview": norm_motion.to_payload(),
            "traces": [t.to_dict() for t in traces],
        }

    @staticmethod
    def _is_imu_npz(filename: str, raw_bytes: bytes) -> bool:
        """探测上传的 .npz 是否属于 DIP-IMU 风格的 6-IMU 数据（含 (T, 6, 3) 加速度数组）。"""
        if not filename.lower().endswith(".npz"):
            return False
        try:
            with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:
                for key in ("acc", "acceleration", "imu_acc"):
                    if key in data.files:
                        arr = np.asarray(data[key])
                        if arr.ndim == 3 and arr.shape[1:] == (6, 3):
                            return True
        except Exception:
            return False
        return False

    def ingest_motion_file(
        self,
        filename: str,
        raw_bytes: bytes,
        label: Optional[str] = None,
        fps: int = 20,
        apply_tpose_calib: bool = False,
    ) -> Dict[str, Any]:
        """直接导入外部 .npy/.npz 文件（自动区分 HumanML3D/SMPL 动捕与 DIP-IMU 风格 6-IMU NPZ）。"""
        if self._is_imu_npz(filename, raw_bytes):
            return self.ingest_imu_file(
                filename=filename,
                raw_bytes=raw_bytes,
                label=label,
                apply_tpose_calib=apply_tpose_calib,
            )

        traces: List[StageTrace] = []

        t0 = time.perf_counter()
        raw_motion = load_motion_from_numpy_bytes(filename=filename, raw_bytes=raw_bytes, fps=fps)
        norm_motion = self.format_converter.normalize_to_humanml3d(raw_motion, target_fps=20)
        feat_shape = tuple(norm_motion.humanml3d_features.shape) if norm_motion.humanml3d_features is not None else ()
        traces.append(StageTrace(
            stage="02_motion_decode_bridge",
            adapter_name=self.format_converter.name,
            mode=self.format_converter.mode,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            note=f"解析 {filename} ({raw_motion.metadata.get('raw_format')}) -> 标准特征 {feat_shape}",
        ))

        t1 = time.perf_counter()
        with self._lock:
            per_adapter = self.personalized_generator
            pid = f"mocap_{uuid.uuid4().hex[:8]}"
        clean_label = (label or Path(filename).stem).strip() or pid
        profile = per_adapter.extract_persona(
            reference_motion=norm_motion,
            persona_id=pid,
            label=f"动捕导入 · {clean_label}",
            description=f"来自 {filename} ({raw_motion.metadata.get('raw_format')}) 的标准三维运动",
        )
        profile.source_type = "dataset"
        with self._lock:
            self.personas[pid] = profile
        traces.append(StageTrace(
            stage="03_persona_extract",
            adapter_name=per_adapter.name,
            mode=per_adapter.mode,
            latency_ms=(time.perf_counter() - t1) * 1000.0,
            note=f"已从动捕序列提取个体画像 {pid}",
        ))

        return {
            "persona": profile.to_public_dict(),
            "reconstructed_preview": norm_motion.to_payload(),
            "traces": [t.to_dict() for t in traces],
        }

    def run_counterfactual(
        self,
        prompt: str,
        persona_id: str,
        intervention_payload: Dict[str, Any],
        duration_sec: float = 4.0,
        seed: int = 42,
        engine_mode: Optional[str] = None,
        use_cache: Optional[bool] = None,
    ) -> CounterfactualResult:
        """执行一次完整的【个性化事实生成 -> 溯因 -> 单变量干预 -> 反事实预测】推演。"""
        with self._lock:
            mode_id = engine_mode if engine_mode in ENGINE_MODES else self.active_mode
            mode_spec = get_mode_spec(mode_id)
            persona = self.personas.get(persona_id) or next(iter(self.personas.values()))
            personas_snapshot = dict(self.personas)
            per_adapter, per_key, per_fb, per_target = self._get_personalize_adapter(mode_id)
            cf_adapter, cf_key, cf_fb, cf_target, route_strategy = self._get_counterfactual_adapter(
                mode_id, str(intervention_payload.get("kind", "joint_constraint"))
            )

        duration_sec = float(np.clip(duration_sec, 2.0, 8.0))
        seed = int(seed)

        preset_raw = str(intervention_payload.get("quality_preset", "balanced")).strip().lower()
        quality_preset = preset_raw if preset_raw in QUALITY_PRESET_STEPS else "balanced"
        dno_steps = int(
            intervention_payload.get("dno_steps") or QUALITY_PRESET_STEPS[quality_preset]
        )

        intervention = InterventionSpec(
            kind=str(intervention_payload.get("kind", "joint_constraint")),
            label=str(intervention_payload.get("label", "")),
            target_persona_id=intervention_payload.get("target_persona_id"),
            target_joint=str(intervention_payload.get("target_joint", "left_knee")),
            strength=float(np.clip(float(intervention_payload.get("strength", 0.75)), 0.1, 1.0)),
            edit_action=str(intervention_payload.get("edit_action", "wave_right_hand")),
            obstacle_x=float(intervention_payload.get("obstacle_x", 0.0)),
            obstacle_z=float(intervention_payload.get("obstacle_z", 1.65)),
            obstacle_radius=float(np.clip(float(intervention_payload.get("obstacle_radius", 0.42)), 0.2, 0.85)),
            quality_preset=quality_preset,
            dno_steps=dno_steps,
        )

        cache_active = self._cache_enabled if use_cache is None else bool(use_cache)
        target_persona = (
            personas_snapshot.get(intervention.target_persona_id)
            if intervention.target_persona_id
            else None
        )
        cache_key = self._make_cache_key(
            mode_id=mode_id,
            per_key=per_key,
            cf_key=cf_key,
            prompt=prompt,
            persona=persona,
            target_persona=target_persona,
            duration_sec=duration_sec,
            seed=seed,
            intervention=intervention,
        )
        with self._lock:
            cached = self._result_cache.get(cache_key) if cache_active else None
        if cached is not None:
            rid = uuid.uuid4().hex[:12]
            hit_routing = {**cached.routing_decision, "cache_hit": True}
            hit_traces = [
                StageTrace(
                    stage="cache_hit",
                    adapter_name=f"{per_adapter.name} -> {cf_adapter.name}",
                    mode=cf_adapter.mode,
                    latency_ms=0.0,
                    note=f"[{mode_spec['short_label']}] 命中本地确定性缓存（复用历史推演结果）",
                )
            ]
            hit_result = CounterfactualResult(
                prompt=cached.prompt,
                seed=cached.seed,
                persona=cached.persona,
                intervention=cached.intervention,
                factual_motion=cached.factual_motion,
                counterfactual_motion=cached.counterfactual_motion,
                intervened_joint_indices=list(cached.intervened_joint_indices),
                obstacle=dict(cached.obstacle) if cached.obstacle else None,
                metrics=cached.metrics,
                pipeline_trace=hit_traces,
                engine_mode=cached.engine_mode,
                routing_decision=hit_routing,
                result_id=rid,
            )
            with self._lock:
                self._store_result(hit_result)
            return hit_result

        routing_decision: Dict[str, Any] = {
            "mode_id": mode_id,
            "mode_label": mode_spec["label"],
            "short_label": mode_spec["short_label"],
            "backbone": mode_spec["backbone"],
            "intervention_kind": intervention.kind,
            "strategy": route_strategy,
            "personalize_target": per_target,
            "personalize_resolved": per_key,
            "personalize_fallback_to_mock": per_fb,
            "counterfactual_target": cf_target,
            "counterfactual_resolved": cf_key,
            "counterfactual_fallback_to_mock": cf_fb,
            "fallback_to_mock": bool(per_fb or cf_fb),
            "persona_has_lora": bool(persona.lora_weights_path),
            "quality_preset": quality_preset,
            "dno_steps": dno_steps,
            "cache_hit": False,
        }

        traces: List[StageTrace] = []

        # 阶段 3：生成事实动作
        t0 = time.perf_counter()
        factual_raw, latent_state = per_adapter.generate_factual(
            prompt=prompt,
            persona=persona,
            duration_sec=duration_sec,
            seed=seed,
        )
        factual_motion = self.format_converter.normalize_to_humanml3d(factual_raw, target_fps=20)
        per_note = f"[{mode_spec['short_label']}] 生成事实动作 ({factual_motion.num_frames} 帧, seed={seed})"
        if per_fb:
            per_note += f" · 目标 {per_target} 待接入，Mock 兜底"
        traces.append(StageTrace(
            stage="03_factual_generate",
            adapter_name=per_adapter.name,
            mode=per_adapter.mode,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            note=per_note,
        ))

        # 阶段 4a：反事实溯因（锁定无关变量）
        t1 = time.perf_counter()
        abducted = cf_adapter.abduct(
            factual_motion=factual_motion,
            prompt=prompt,
            persona=persona,
            latent_state=latent_state,
        )
        abduct_note = f"[{mode_spec['short_label']}] 锁定随机相位、文本语义与个体底色"
        if mode_id == "zeroshot_cascade" and intervention.kind in ("joint_constraint", "trajectory_avoid"):
            abduct_note = f"[{mode_spec['short_label']}] 263维级联锚定事实动作（供 DNO 物理反演）"
        traces.append(StageTrace(
            stage="04a_cf_abduction",
            adapter_name=cf_adapter.name,
            mode=cf_adapter.mode,
            latency_ms=(time.perf_counter() - t1) * 1000.0,
            note=abduct_note,
        ))

        # 阶段 4b：干预 + 预测
        t2 = time.perf_counter()
        cf_motion, intervened_indices, obstacle = cf_adapter.intervene_and_predict(
            abducted_state=abducted,
            intervention=intervention,
            available_personas=personas_snapshot,
        )
        cf_note = f"{route_strategy}（{cf_motion.num_frames} 帧）"
        if cf_fb:
            cf_note += f" · 目标 {cf_target} 待接入，Mock 兜底"
        traces.append(StageTrace(
            stage="04b_cf_intervene_predict",
            adapter_name=cf_adapter.name,
            mode=cf_adapter.mode,
            latency_ms=(time.perf_counter() - t2) * 1000.0,
            note=cf_note,
        ))

        # 确保反事实动作也带有标准 263 维 HumanML3D 特征，便于直接导出 .npy 或送入下游评测
        cf_norm = self.format_converter.normalize_to_humanml3d(cf_motion, target_fps=factual_motion.fps)
        metrics = compute_counterfactual_metrics(
            factual=factual_motion,
            cf=cf_norm,
            intervened_indices=intervened_indices,
            obstacle=obstacle,
        )

        rid = uuid.uuid4().hex[:12]
        result = CounterfactualResult(
            prompt=prompt,
            seed=seed,
            persona=persona,
            intervention=intervention,
            factual_motion=factual_motion,
            counterfactual_motion=cf_norm,
            intervened_joint_indices=intervened_indices,
            obstacle=obstacle,
            metrics=metrics,
            pipeline_trace=traces,
            engine_mode=mode_id,
            routing_decision=routing_decision,
            result_id=rid,
        )
        with self._lock:
            if cache_active:
                if len(self._result_cache) >= 64:
                    self._result_cache.pop(next(iter(self._result_cache)))
                self._result_cache[cache_key] = result
            self._store_result(result)
        return result

    def _store_result(self, result: CounterfactualResult) -> None:
        if len(self._result_store) >= 64:
            self._result_store.pop(next(iter(self._result_store)))
        self._result_store[result.result_id] = result
        self._last_result = result

    def export_last_motion(
        self,
        target: str = "counterfactual",
        fmt: str = "npy",
        result_id: Optional[str] = None,
    ) -> Tuple[bytes, str, str]:
        """导出指定 result_id（或最近一次）推演的事实/反事实动作（支持 263 维 .npy 与 .json）。"""
        with self._lock:
            res = self._result_store.get(result_id) if result_id else self._last_result
        if res is None:
            raise ValueError("未找到对应的推演结果，请先运行推演后再导出。")
        if target not in ("factual", "counterfactual"):
            target = "counterfactual"
        if fmt not in ("npy", "json"):
            fmt = "npy"

        motion = res.factual_motion if target == "factual" else res.counterfactual_motion
        raw_prefix = f"kinecf_{res.engine_mode}_{target}_{res.intervention.kind}_seed{res.seed}"
        prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_prefix)

        if fmt == "json":
            payload = {
                "result_id": res.result_id,
                "engine_mode": res.engine_mode,
                "routing_decision": res.routing_decision,
                "prompt": res.prompt,
                "seed": res.seed,
                "target": target,
                "motion": motion.to_payload(),
                "metrics": res.metrics,
            }
            raw = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
            return raw, f"{prefix}.json", "application/json; charset=utf-8"

        # 默认导出标准 HumanML3D (T, 263) .npy 文件
        feats = motion.humanml3d_features
        if feats is None:
            norm = self.format_converter.normalize_to_humanml3d(motion, target_fps=20)
            feats = norm.humanml3d_features
        buf = io.BytesIO()
        np.save(buf, np.asarray(feats, dtype=np.float32), allow_pickle=False)
        return buf.getvalue(), f"{prefix}_263d.npy", "application/octet-stream"

    @staticmethod
    def _persona_fingerprint(p: Optional[PersonaProfile]) -> Dict[str, Any]:
        if p is None:
            return {}
        return {
            "id": p.persona_id,
            "source_type": p.source_type,
            "traits": p.traits,
            "lora": p.lora_weights_path,
            "emb_len": len(p.embedding) if p.embedding is not None else 0,
        }

    @classmethod
    def _make_cache_key(
        cls,
        mode_id: str,
        per_key: str,
        cf_key: str,
        prompt: str,
        persona: PersonaProfile,
        target_persona: Optional[PersonaProfile],
        duration_sec: float,
        seed: int,
        intervention: InterventionSpec,
    ) -> str:
        raw = json.dumps(
            {
                "mode_id": mode_id,
                "per": per_key,
                "cf": cf_key,
                "prompt": prompt,
                "persona": cls._persona_fingerprint(persona),
                "target_persona": cls._persona_fingerprint(target_persona),
                "duration_sec": round(duration_sec, 3),
                "seed": seed,
                "iv": {
                    "kind": intervention.kind,
                    "target_persona_id": intervention.target_persona_id,
                    "target_joint": intervention.target_joint,
                    "strength": round(intervention.strength, 4),
                    "edit_action": intervention.edit_action,
                    "obstacle_x": round(intervention.obstacle_x, 4),
                    "obstacle_z": round(intervention.obstacle_z, 4),
                    "obstacle_radius": round(intervention.obstacle_radius, 4),
                    "quality_preset": intervention.quality_preset,
                    "dno_steps": intervention.dno_steps,
                },
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
