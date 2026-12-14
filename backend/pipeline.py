"""核心业务流水线编排器。

串联四大插槽：
1. 稀疏 IMU 重建 (BaseIMUReconstructor)
2. SMPL <-> HumanML3D 格式桥接 (BaseFormatConverter)
3. 文本引导个性化生成 (BasePersonalizedGenerator)
4. 反事实推理引擎：溯因 -> 干预 -> 预测 (BaseCounterfactualEngine)
"""

from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from backend.adapters.humanml3d_format import load_motion_from_numpy_bytes
from backend.registry import build_adapters
from backend.schemas import (
    CounterfactualResult,
    IMUSequence,
    InterventionSpec,
    JOINT_NAMES,
    MotionSequence,
    PersonaProfile,
    StageTrace,
)


class MotionCounterfactualPipeline:
    """全链路编排器：前端 API 只与本类交互，不直接耦合具体算法模型。"""

    def __init__(
        self,
        sample_imu_dir: Optional[Path] = None,
        sample_motion_dir: Optional[Path] = None,
    ) -> None:
        adapters = build_adapters()
        self.imu_reconstructor = adapters["imu"]
        self.format_converter = adapters["format"]
        self.personalized_generator = adapters["personalize"]
        self.counterfactual_engine = adapters["counterfactual"]
        self.sample_imu_dir = sample_imu_dir
        self.sample_motion_dir = sample_motion_dir

        self.personas: Dict[str, PersonaProfile] = {}
        self._init_preset_personas()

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
                if p.is_file() and p.suffix.lower() in {".csv", ".json"}
            )
        sample_motions: List[str] = []
        if self.sample_motion_dir and self.sample_motion_dir.exists():
            sample_motions = sorted(
                p.name for p in self.sample_motion_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".npy", ".npz"}
            )

        return {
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
    ) -> Dict[str, Any]:
        """接收上传的 IMU 文件（CSV 或 JSON），跑通【插槽 1 -> 插槽 2 -> 插槽 3 画像提取】。"""
        imu_seq = self._parse_imu_bytes(filename, raw_bytes)
        traces: List[StageTrace] = []

        t0 = time.perf_counter()
        raw_motion = self.imu_reconstructor.reconstruct(imu_seq)
        traces.append(StageTrace(
            stage="01_imu_reconstruct",
            adapter_name=self.imu_reconstructor.name,
            mode=self.imu_reconstructor.mode,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            note=f"解析 {filename} -> 重建 {raw_motion.num_frames} 帧 @ {raw_motion.fps}fps",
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
        pid = f"imu_{len(self.personas) + 1}_{int(time.time()) % 10000}"
        clean_label = (label or Path(filename).stem).strip() or pid
        profile = self.personalized_generator.extract_persona(
            reference_motion=norm_motion,
            persona_id=pid,
            label=f"IMU 导入 · {clean_label}",
            description=f"来自传感器文件 {filename} 的重建参考动作",
        )
        self.personas[pid] = profile
        traces.append(StageTrace(
            stage="03_persona_extract",
            adapter_name=self.personalized_generator.name,
            mode=self.personalized_generator.mode,
            latency_ms=(time.perf_counter() - t2) * 1000.0,
            note=f"已注册个体画像 {pid}",
        ))

        return {
            "persona": profile.to_public_dict(),
            "reconstructed_preview": norm_motion.to_payload(),
            "traces": [t.to_dict() for t in traces],
        }

    def ingest_motion_file(
        self,
        filename: str,
        raw_bytes: bytes,
        label: Optional[str] = None,
        fps: int = 20,
    ) -> Dict[str, Any]:
        """直接导入外部 .npy/.npz 动捕序列（HumanML3D 263 维或 SMPL 22/24 关节）。"""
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
        pid = f"mocap_{len(self.personas) + 1}_{int(time.time()) % 10000}"
        clean_label = (label or Path(filename).stem).strip() or pid
        profile = self.personalized_generator.extract_persona(
            reference_motion=norm_motion,
            persona_id=pid,
            label=f"动捕导入 · {clean_label}",
            description=f"来自 {filename} ({raw_motion.metadata.get('raw_format')}) 的标准三维运动",
        )
        profile.source_type = "dataset"
        self.personas[pid] = profile
        traces.append(StageTrace(
            stage="03_persona_extract",
            adapter_name=self.personalized_generator.name,
            mode=self.personalized_generator.mode,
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
    ) -> CounterfactualResult:
        """执行一次完整的【个性化事实生成 -> 溯因 -> 单变量干预 -> 反事实预测】推演。"""
        persona = self.personas.get(persona_id) or next(iter(self.personas.values()))
        duration_sec = float(np.clip(duration_sec, 2.0, 8.0))
        seed = int(seed)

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
        )

        traces: List[StageTrace] = []

        # 阶段 3：生成事实动作
        t0 = time.perf_counter()
        factual_raw, latent_state = self.personalized_generator.generate_factual(
            prompt=prompt,
            persona=persona,
            duration_sec=duration_sec,
            seed=seed,
        )
        factual_motion = self.format_converter.normalize_to_humanml3d(factual_raw, target_fps=20)
        traces.append(StageTrace(
            stage="03_factual_generate",
            adapter_name=self.personalized_generator.name,
            mode=self.personalized_generator.mode,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            note=f"生成事实动作 ({factual_motion.num_frames} 帧, seed={seed})",
        ))

        # 阶段 4a：反事实溯因（锁定无关变量）
        t1 = time.perf_counter()
        abducted = self.counterfactual_engine.abduct(
            factual_motion=factual_motion,
            prompt=prompt,
            persona=persona,
            latent_state=latent_state,
        )
        traces.append(StageTrace(
            stage="04a_cf_abduction",
            adapter_name=self.counterfactual_engine.name,
            mode=self.counterfactual_engine.mode,
            latency_ms=(time.perf_counter() - t1) * 1000.0,
            note="锁定初始随机相位、文本语义与个体底色",
        ))

        # 阶段 4b：干预 + 预测
        t2 = time.perf_counter()
        cf_motion, intervened_indices, obstacle = self.counterfactual_engine.intervene_and_predict(
            abducted_state=abducted,
            intervention=intervention,
            available_personas=self.personas,
        )
        traces.append(StageTrace(
            stage="04b_cf_intervene_predict",
            adapter_name=self.counterfactual_engine.name,
            mode=self.counterfactual_engine.mode,
            latency_ms=(time.perf_counter() - t2) * 1000.0,
            note=f"执行 {intervention.kind} 干预并预测 {cf_motion.num_frames} 帧反事实序列",
        ))

        metrics = self._compute_metrics(factual_motion, cf_motion, intervened_indices)

        return CounterfactualResult(
            prompt=prompt,
            seed=seed,
            persona=persona,
            intervention=intervention,
            factual_motion=factual_motion,
            counterfactual_motion=cf_motion,
            intervened_joint_indices=intervened_indices,
            obstacle=obstacle,
            metrics=metrics,
            pipeline_trace=traces,
        )

    @staticmethod
    def _compute_metrics(
        factual: MotionSequence,
        cf: MotionSequence,
        intervened_indices: List[int],
    ) -> Dict[str, Any]:
        """完全基于真实生成的 (T, 22, 3) 三维坐标计算量化对比指标（无虚构数值）。"""
        t_min = min(factual.num_frames, cf.num_frames)
        f_j = factual.joint_positions[:t_min]
        c_j = cf.joint_positions[:t_min]

        # 逐帧逐关节欧氏位移（单位：厘米）
        diff_cm = np.linalg.norm(c_j - f_j, axis=-1) * 100.0  # (T, 22)
        per_joint_mean = np.mean(diff_cm, axis=0)
        per_joint_peak = np.max(diff_cm, axis=0)

        iv_set = set(intervened_indices)
        non_iv_indices = [idx for idx in range(22) if idx not in iv_set]

        iv_mean = float(np.mean(diff_cm[:, intervened_indices])) if intervened_indices else 0.0
        iv_peak = float(np.max(diff_cm[:, intervened_indices])) if intervened_indices else 0.0
        non_iv_mean = float(np.mean(diff_cm[:, non_iv_indices])) if non_iv_indices else 0.0
        root_xz_delta = float(np.mean(np.linalg.norm(c_j[:, 0, [0, 2]] - f_j[:, 0, [0, 2]], axis=-1)) * 100.0)

        joint_table = []
        for idx, jname in enumerate(JOINT_NAMES):
            joint_table.append({
                "index": idx,
                "name": jname,
                "mean_cm": round(float(per_joint_mean[idx]), 2),
                "peak_cm": round(float(per_joint_peak[idx]), 2),
                "intervened": idx in iv_set,
            })
        joint_table.sort(key=lambda r: r["mean_cm"], reverse=True)

        return {
            "frames": t_min,
            "fps": factual.fps,
            "mean_joint_disp_cm": round(float(np.mean(diff_cm)), 2),
            "intervened_mean_disp_cm": round(iv_mean, 2),
            "intervened_peak_disp_cm": round(iv_peak, 2),
            "unintervened_drift_cm": round(non_iv_mean, 2),
            "root_xz_delta_cm": round(root_xz_delta, 2),
            "per_frame_mean_cm": [round(float(v), 2) for v in np.mean(diff_cm, axis=1)],
            "joint_diffs": joint_table,
        }

    @staticmethod
    def _parse_imu_bytes(filename: str, raw_bytes: bytes) -> IMUSequence:
        """解析上传的 CSV 或 JSON IMU 数据文件。"""
        text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
        if filename.lower().endswith(".json"):
            obj = json.loads(text)
            acc = np.asarray(obj.get("acceleration", []), dtype=np.float64)
            if acc.ndim != 3 or acc.shape[1:] != (6, 3):
                acc = np.zeros((120, 6, 3), dtype=np.float64)
            return IMUSequence(
                source_name=filename,
                fps=int(obj.get("fps", 60)),
                acceleration=acc,
                metadata=obj.get("metadata", {}),
            )

        # CSV 解析：支持按行存放 18 列加速度 (6 传感器 * xyz) 或带时间戳的 19 列
        reader = csv.reader(io.StringIO(text))
        rows = []
        for row in reader:
            vals = []
            for cell in row:
                try:
                    vals.append(float(cell.strip()))
                except ValueError:
                    vals = []
                    break
            if len(vals) >= 18:
                rows.append(vals[-18:])
        if rows:
            acc = np.asarray(rows, dtype=np.float64).reshape(-1, 6, 3)
        else:
            acc = np.zeros((120, 6, 3), dtype=np.float64)
        return IMUSequence(source_name=filename, fps=60, acceleration=acc)
