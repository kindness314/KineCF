"""KineCF 核心契约、HumanML3D 263 维格式往返精度与全链路单元测试。

运行方式：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import unittest
from pathlib import Path
import numpy as np

from backend.adapters.humanml3d_format import (
    HumanML3DFormatConverter,
    joints_to_humanml3d_263,
    load_motion_from_numpy_bytes,
    recover_from_ric_263,
)
from backend.adapters.kinematics import synthesize_motion
from backend.pipeline import MotionCounterfactualPipeline
from backend.schemas import MotionSequence

ROOT = Path(__file__).resolve().parents[1]


class TestHumanML3DFormatBridge(unittest.TestCase):
    def test_263_roundtrip_accuracy(self) -> None:
        """验证 (T, 22, 3) -> HumanML3D (T, 263) -> recover_from_ric (T, 22, 3) 无损往返。"""
        joints, _, _ = synthesize_motion(
            prompt="向前平稳行走四秒",
            traits={"cadence": 1.1, "stride_scale": 1.05, "torso_lean": 0.12, "arm_swing": 0.65},
            duration_sec=3.0,
            fps=20,
            seed=123,
        )
        feats, tf = joints_to_humanml3d_263(joints)
        self.assertEqual(feats.shape, (60, 263))
        self.assertEqual(feats.dtype, np.float32)

        recovered = recover_from_ric_263(feats, center_z=False)
        self.assertEqual(recovered.shape, joints.shape)

        # 将原序列变换到与 HumanML3D 相同的规范化起始坐标系，逐帧逐关节比对重建误差
        canon = joints.copy()
        canon[:, :, 0] -= tf["init_x"]
        canon[:, :, 2] -= tf["init_z"]
        c, s = np.cos(-tf["init_yaw"]), np.sin(-tf["init_yaw"])
        x, z = canon[:, :, 0].copy(), canon[:, :, 2].copy()
        canon[:, :, 0] = c * x + s * z
        canon[:, :, 2] = -s * x + c * z

        max_err_m = float(np.max(np.abs(recovered - canon)))
        self.assertLess(max_err_m, 1e-4, f"263 维往返重建最大误差过大: {max_err_m}")

    def test_fps_resample_and_smpl24_slice(self) -> None:
        """验证 60fps SMPL 24 关节自动下采样至 20fps 并切片为 22 关节 + 263 维特征。"""
        joints22, _, _ = synthesize_motion(prompt="walk", traits={}, duration_sec=2.0, fps=60, seed=5)
        joints24 = np.concatenate([joints22, np.zeros((joints22.shape[0], 2, 3))], axis=1)
        motion = MotionSequence(fps=60, joint_positions=joints24)

        conv = HumanML3DFormatConverter()
        self.assertEqual(conv.mode, "real")
        norm = conv.normalize_to_humanml3d(motion, target_fps=20)
        self.assertEqual(norm.fps, 20)
        self.assertEqual(norm.joint_positions.shape[1:], (22, 3))
        self.assertEqual(norm.humanml3d_features.shape, (norm.num_frames, 263))

    def test_load_sample_npy_and_npz(self) -> None:
        """验证 data/sample_motions 下的 .npy (263维) 和 .npz (22关节) 文件可直接解析。"""
        motion_dir = ROOT / "data" / "sample_motions"
        npy_path = motion_dir / "humanml3d_263_walk_sample.npy"
        npz_path = motion_dir / "smpl22_jog_sample.npz"

        m1 = load_motion_from_numpy_bytes(npy_path.name, npy_path.read_bytes())
        self.assertEqual(m1.joint_positions.shape, (80, 22, 3))
        self.assertEqual(m1.humanml3d_features.shape, (80, 263))

        m2 = load_motion_from_numpy_bytes(npz_path.name, npz_path.read_bytes())
        self.assertEqual(m2.joint_positions.shape, (80, 22, 3))
        self.assertEqual(m2.humanml3d_features.shape, (80, 263))


class TestCounterfactualPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.pipeline = MotionCounterfactualPipeline(
            sample_imu_dir=ROOT / "data" / "sample_imu",
            sample_motion_dir=ROOT / "data" / "sample_motions",
        )

    def test_status_reports_real_format_slot(self) -> None:
        st = self.pipeline.get_system_status()
        slots = {s["slot_id"]: s for s in st["slots"]}
        self.assertEqual(slots["02_format"]["mode"], "real")
        self.assertGreaterEqual(len(st["sample_imu_files"]), 2)
        self.assertGreaterEqual(len(st["sample_motion_files"]), 2)

    def test_text_edit_preserves_unintervened_body(self) -> None:
        """验证局部挥手反事实干预中，未干预关节严格保持 0 漂移。"""
        res = self.pipeline.run_counterfactual(
            prompt="向前平稳行走四秒",
            persona_id="subject_a",
            intervention_payload={"kind": "text_edit", "edit_action": "wave_right_hand", "strength": 0.9},
            duration_sec=4.0,
            seed=42,
        )
        self.assertGreater(res.metrics["intervened_peak_disp_cm"], 20.0)
        self.assertEqual(res.metrics["unintervened_drift_cm"], 0.0)

    def test_ingest_motion_registers_persona(self) -> None:
        sample = ROOT / "data" / "sample_motions" / "humanml3d_263_walk_sample.npy"
        out = self.pipeline.ingest_motion_file(sample.name, sample.read_bytes())
        pid = out["persona"]["persona_id"]
        self.assertIn(pid, self.pipeline.personas)
        self.assertEqual(out["persona"]["source_type"], "dataset")


if __name__ == "__main__":
    unittest.main()
