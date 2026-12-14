"""KineCF 核心契约、HumanML3D 263 维格式往返精度与全链路单元测试。

运行方式：
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
import numpy as np

from backend.adapters.humanml3d_format import (
    HumanML3DFormatConverter,
    denormalize_humanml3d_263,
    joints_to_humanml3d_263,
    load_motion_from_numpy_bytes,
    normalize_humanml3d_263,
    recover_from_ric_263,
)
from backend.adapters.kinematics import synthesize_motion
from backend.adapters.worker_client import (
    RemoteCounterfactualEngine,
    RemoteIMUReconstructor,
    RemotePersonalizedGenerator,
    decode_json_safe,
    encode_json_safe,
)
from backend.imu_calibration import (
    calibrate_tpose,
    parse_imu_bytes,
    quat_to_rotmat,
)
from backend.pipeline import MotionCounterfactualPipeline
from backend.schemas import IMUSequence, InterventionSpec, MotionSequence
from scripts.worker_server_template import DemoWorkerBackend, create_worker_handler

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

    def test_humanml3d_official_half_angle_and_zscore(self) -> None:
        """验证 feat[:, 0] 严格遵循官方 HumanML3D 半角旋转约定与归一化往返。"""
        base, _, _ = synthesize_motion(prompt="walk", traits={}, duration_sec=2.0, fps=20, seed=7)
        # 取首帧姿态平滑左转 90° (yaw: 0 -> +pi/2)，消除步态扭肩引起的微小初始/末尾 yaw 差
        t_len = base.shape[0]
        static_pose = np.broadcast_to(base[0:1], base.shape).copy()
        angles = np.linspace(0.0, np.pi / 2.0, t_len)
        turned = static_pose.copy()
        for i, ang in enumerate(angles):
            c, s = np.cos(ang), np.sin(ang)
            x, z = static_pose[i, :, 0], static_pose[i, :, 2]
            turned[i, :, 0] = c * x + s * z
            turned[i, :, 2] = -s * x + c * z

        feats, tf = joints_to_humanml3d_263(turned)
        # 官方约定：左转 +pi/2 对应 cumsum(r_rot_vel) == -pi/4
        self.assertAlmostEqual(float(np.sum(feats[:-1, 0])), -np.pi / 4.0, places=5)

        rec = recover_from_ric_263(feats, center_z=False, official_half_angle=True)
        canon = turned.copy()
        canon[:, :, 0] -= tf["init_x"]
        canon[:, :, 2] -= tf["init_z"]
        c0, s0 = np.cos(-tf["init_yaw"]), np.sin(-tf["init_yaw"])
        x0, z0 = canon[:, :, 0].copy(), canon[:, :, 2].copy()
        canon[:, :, 0] = c0 * x0 + s0 * z0
        canon[:, :, 2] = -s0 * x0 + c0 * z0
        self.assertLess(float(np.max(np.abs(rec - canon))), 1e-4)

        mean = np.linspace(-1.0, 1.0, 263, dtype=np.float32)
        std = np.full(263, 2.5, dtype=np.float32)
        normed = normalize_humanml3d_263(feats, mean, std)
        restored = denormalize_humanml3d_263(normed, mean, std)
        self.assertLess(float(np.max(np.abs(restored - feats))), 1e-5)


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

    def test_dual_mode_status_and_switching(self) -> None:
        """验证双模式状态上报、动态切换与按干预类型的路由决策。"""
        st = self.pipeline.get_system_status()
        self.assertEqual(st["active_mode"], "zeroshot_cascade")
        mode_ids = {m["mode_id"] for m in st["engine_modes"]}
        self.assertEqual(mode_ids, {"zeroshot_cascade", "lora_unified"})

        # 模式 A：swap_persona 指向 smoodi_cf，joint_constraint 指向 dno（无真实权重时平滑 Mock 兜底）
        res_a_swap = self.pipeline.run_counterfactual(
            prompt="向前平稳行走四秒",
            persona_id="subject_a",
            intervention_payload={"kind": "swap_persona", "target_persona_id": "subject_b"},
            engine_mode="zeroshot_cascade",
        )
        self.assertEqual(res_a_swap.engine_mode, "zeroshot_cascade")
        self.assertEqual(res_a_swap.routing_decision["personalize_target"], "smoodi")
        self.assertEqual(res_a_swap.routing_decision["counterfactual_target"], "smoodi_cf")
        self.assertTrue(res_a_swap.routing_decision["fallback_to_mock"])

        res_a_joint = self.pipeline.run_counterfactual(
            prompt="向前平稳行走四秒",
            persona_id="subject_a",
            intervention_payload={"kind": "joint_constraint", "target_joint": "left_knee"},
            engine_mode="zeroshot_cascade",
        )
        self.assertEqual(res_a_joint.routing_decision["counterfactual_target"], "dno")

        # 切换默认模式到模式 B（精调同底座）
        st_b = self.pipeline.set_engine_mode("lora_unified")
        self.assertEqual(st_b["active_mode"], "lora_unified")
        res_b = self.pipeline.run_counterfactual(
            prompt="向前平稳行走四秒",
            persona_id="subject_a",
            intervention_payload={"kind": "trajectory_avoid", "obstacle_z": 1.65},
        )
        self.assertEqual(res_b.engine_mode, "lora_unified")
        self.assertEqual(res_b.routing_decision["personalize_target"], "lora_mdm")
        self.assertEqual(res_b.routing_decision["counterfactual_target"], "dno")

        with self.assertRaises(ValueError):
            self.pipeline.set_engine_mode("nonexistent_mode")

    def test_physical_metrics_and_obstacle_eval(self) -> None:
        """验证物理合理性指标、解剖角变化与障碍物避障判定均基于真实三维坐标计算。"""
        res_avoid = self.pipeline.run_counterfactual(
            prompt="向前平稳行走四秒",
            persona_id="subject_a",
            intervention_payload={
                "kind": "trajectory_avoid",
                "obstacle_x": 0.0,
                "obstacle_z": 1.65,
                "obstacle_radius": 0.42,
                "strength": 0.9,
            },
            duration_sec=4.0,
            seed=42,
        )
        m = res_avoid.metrics
        self.assertIn("factual_physics", m)
        self.assertIn("cf_physics", m)
        self.assertIn("isolation_ratio", m)
        self.assertIsNotNone(m["obstacle_eval"])
        self.assertGreater(
            m["obstacle_eval"]["cf_min_clearance_cm"],
            m["obstacle_eval"]["factual_min_clearance_cm"],
        )
        # 避障全局平移虽大，但骨盆根不变局部未干预漂移应保持极低（上半身习惯保真）
        self.assertLess(m["local_unintervened_drift_cm"], 1.0)
        self.assertGreater(m["local_isolation_ratio"], 50.0)

    def test_cache_non_mutating_and_result_id_export(self) -> None:
        """验证缓存命中不原地篡改原结果、带独立 result_id 按次精确导出 263 维 .npy。"""
        first = self.pipeline.run_counterfactual(
            prompt="向前平稳行走四秒",
            persona_id="subject_a",
            intervention_payload={"kind": "joint_constraint", "target_joint": "left_knee", "strength": 0.75},
            seed=77,
        )
        self.assertFalse(first.routing_decision["cache_hit"])
        self.assertTrue(bool(first.result_id))

        second = self.pipeline.run_counterfactual(
            prompt="向前平稳行走四秒",
            persona_id="subject_a",
            intervention_payload={"kind": "joint_constraint", "target_joint": "left_knee", "strength": 0.75},
            seed=77,
        )
        self.assertTrue(second.routing_decision["cache_hit"])
        # 首次结果字典不能被缓存命中原地篡改
        self.assertFalse(first.routing_decision["cache_hit"])
        self.assertNotEqual(first.result_id, second.result_id)
        self.assertEqual(second.pipeline_trace[0].stage, "cache_hit")

        # 再跑一个不同推演，验证按 first.result_id 仍能精确导出第一次结果
        other = self.pipeline.run_counterfactual(
            prompt="沿直线匀速慢跑",
            persona_id="subject_b",
            intervention_payload={"kind": "text_edit", "edit_action": "wave_right_hand"},
            seed=99,
        )
        self.assertNotEqual(other.result_id, first.result_id)

        npy_bytes, npy_name, _ = self.pipeline.export_last_motion(
            target="counterfactual", fmt="npy", result_id=first.result_id
        )
        self.assertIn("joint_constraint", npy_name)
        self.assertTrue(npy_name.endswith("_263d.npy"))
        arr = np.load(io.BytesIO(npy_bytes), allow_pickle=False)
        self.assertEqual(arr.ndim, 2)
        self.assertEqual(arr.shape[1], 263)

        json_bytes, json_name, _ = self.pipeline.export_last_motion(
            target="factual", fmt="json", result_id=other.result_id
        )
        self.assertTrue(json_name.endswith(".json"))
        parsed = json.loads(json_bytes.decode("utf-8"))
        self.assertEqual(parsed["target"], "factual")
        self.assertEqual(parsed["result_id"], other.result_id)

    def test_dip_imu_npz_auto_routed_via_motion_upload(self) -> None:
        """验证通过通用动捕上传入口提交 DIP-IMU 风格 .npz 时自动转交插槽 1 重建。"""
        buf = io.BytesIO()
        np.savez(
            buf,
            acc=np.zeros((60, 6, 3), dtype=np.float32),
            ori=np.broadcast_to(np.eye(3, dtype=np.float32), (60, 6, 3, 3)),
            fps=np.array([60]),
        )
        out = self.pipeline.ingest_motion_file("dip_test.npz", buf.getvalue(), apply_tpose_calib=True)
        self.assertEqual(out["traces"][0]["stage"], "01_imu_reconstruct")
        self.assertIn("T-pose", out["traces"][0]["note"])


class TestIMUCalibrationAndWorkerBridge(unittest.TestCase):
    def test_tpose_calibration_removes_offset_and_gravity(self) -> None:
        """验证绕 X 轴倾斜佩戴传感器时，T-pose 静态标定能准确恢复动态世界自由加速度与骨骼朝向。"""
        # 构造绕 X 轴倾斜 90° 的静态佩戴四元数 [cos(45°), sin(45°), 0, 0]
        q_init = np.array([np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0], dtype=np.float64)
        rot_init = quat_to_rotmat(q_init)
        self.assertAlmostEqual(float(np.linalg.det(rot_init)), 1.0, places=6)

        t_len = 60
        ori_raw = np.broadcast_to(q_init, (t_len, 6, 4)).copy()
        g_world = np.array([0.0, 9.81, 0.0], dtype=np.float64)
        dyn_world = np.array([2.0, 0.0, -1.5], dtype=np.float64)

        # 前 30 帧静止受重力，后 30 帧施加已知世界系动态加速度，转换到倾斜传感器局部系
        acc_raw = np.zeros((t_len, 6, 3), dtype=np.float64)
        for i in range(t_len):
            a_w = g_world if i < 30 else (g_world + dyn_world)
            acc_raw[i, :, :] = rot_init.T @ a_w

        acc_cal, ori_cal, info = calibrate_tpose(acc_raw, ori_raw, calib_frames=30)
        self.assertTrue(info["calibrated"])
        self.assertAlmostEqual(info["mean_gravity_est_m_s2"], 9.81, places=2)
        self.assertLess(float(np.max(np.abs(acc_cal[:30]))), 1e-6)
        self.assertLess(float(np.max(np.abs(acc_cal[30:] - dyn_world))), 1e-6)
        eye = np.broadcast_to(np.eye(3), (t_len, 6, 3, 3))
        self.assertLess(float(np.max(np.abs(ori_cal - eye))), 1e-6)

    def test_parse_imu_42col_csv_and_npz(self) -> None:
        """验证 42 列加速度+四元数 CSV 及 DIP-IMU 风格 NPZ 解析。"""
        row = []
        for _ in range(6):
            row.extend([0.0, 9.81, 0.0, 1.0, 0.0, 0.0, 0.0])
        csv_text = "\n".join([",".join(map(str, row))] * 40).encode("utf-8")
        seq = parse_imu_bytes("test_42.csv", csv_text, apply_tpose_calib=True, calib_frames=20)
        self.assertEqual(seq.acceleration.shape, (40, 6, 3))
        self.assertEqual(seq.orientation.shape, (40, 6, 3, 3))
        self.assertEqual(seq.metadata["raw_format"], "imu_csv_acc_quat_42")

        buf = io.BytesIO()
        np.savez(
            buf,
            acc=np.zeros((50, 6, 3), dtype=np.float32),
            ori=np.broadcast_to(np.eye(3, dtype=np.float32), (50, 6, 3, 3)),
            fps=np.array([60]),
        )
        seq_npz = parse_imu_bytes("dip_sample.npz", buf.getvalue(), apply_tpose_calib=False)
        self.assertEqual(seq_npz.fps, 60)
        self.assertEqual(seq_npz.acceleration.shape, (50, 6, 3))
        self.assertEqual(seq_npz.orientation.shape, (50, 6, 3, 3))

    def test_isolated_worker_http_roundtrip(self) -> None:
        """验证隔离环境 HTTP Worker 客户端与服务端全链路联调（无需 GPU）。"""
        backend = DemoWorkerBackend(worker_name="test_worker")
        server = ThreadingHTTPServer(("127.0.0.1", 0), create_worker_handler(backend))
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{port}"
        try:
            imu_client = RemoteIMUReconstructor(base_url)
            per_client = RemotePersonalizedGenerator(base_url)
            cf_client = RemoteCounterfactualEngine(base_url)

            imu_seq = IMUSequence(
                source_name="smoke.csv",
                fps=60,
                acceleration=np.zeros((120, 6, 3), dtype=np.float64),
            )
            reconstructed = imu_client.reconstruct(imu_seq)
            self.assertEqual(reconstructed.joint_positions.shape[1:], (22, 3))

            profile = per_client.extract_persona(reconstructed, "remote_u1", "远端画像")
            factual, latent = per_client.generate_factual("向前平稳行走四秒", profile, 3.0, 42)
            self.assertEqual(factual.joint_positions.shape[1:], (22, 3))

            # 验证含扩散噪声 z_T (ndarray) 的 latent_state 可跨 HTTP Worker 无损往返
            z_t = np.linspace(-1.0, 1.0, 24, dtype=np.float32).reshape(1, 4, 6)
            roundtrip_latent = decode_json_safe(encode_json_safe({"z_T": z_t, "seed": 42}))
            self.assertIsInstance(roundtrip_latent["z_T"], np.ndarray)
            self.assertEqual(roundtrip_latent["z_T"].shape, z_t.shape)
            self.assertLess(float(np.max(np.abs(roundtrip_latent["z_T"] - z_t))), 1e-6)

            latent_with_zt = {**latent, "z_T": z_t}
            abducted = cf_client.abduct(factual, "向前平稳行走四秒", profile, latent_with_zt)
            cf_motion, indices, obstacle = cf_client.intervene_and_predict(
                abducted_state=abducted,
                intervention=InterventionSpec(kind="joint_constraint", target_joint="left_knee", strength=0.8),
                available_personas={"remote_u1": profile},
            )
            self.assertEqual(cf_motion.joint_positions.shape[1:], (22, 3))
            self.assertGreater(len(indices), 0)
            self.assertIsNone(obstacle)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
