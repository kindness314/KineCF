"""隔离 Conda 环境通用模型推理 Worker 服务模板（零第三方 Web 框架依赖）。

用法示例：
1. 无 GPU 联调测试（使用内置占位内核验证 HTTP 桥接链路）：
       python scripts/worker_server_template.py --port 8102 --demo
   随后在主工作台终端设置：
       $env:KINE_WORKER_SMOODI_URL="http://127.0.0.1:8102"
       $env:KINE_WORKER_DNO_URL="http://127.0.0.1:8102"
       python app.py

2. 真实模型部署（在 kine-pip / kine-smoodi / kine-mdm 各自 conda 环境中）：
   复制本文件为对应模型的 worker（例如 scripts/worker_smoodi.py），
   将 DemoWorkerBackend 替换为真实的 PIP / SMooDi / LoRA-MDM / DNO 模型调用即可。
"""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

# 允许从任意工作目录运行本脚本
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.adapters.mock_counterfactual import MockCounterfactualEngine
from backend.adapters.mock_imu import MockIMUReconstructor
from backend.adapters.mock_personalize import MockPersonalizedGenerator
from backend.adapters.worker_client import (
    decode_json_safe,
    decode_ndarray,
    deserialize_motion,
    deserialize_persona,
    encode_json_safe,
    serialize_motion,
    serialize_persona,
)
from backend.schemas import IMUSequence, InterventionSpec

MAX_WORKER_BODY_BYTES = 64 * 1024 * 1024  # 64 MB 限制


class DemoWorkerBackend:
    """默认联调用后端：演示所有 Worker 接口的输入输出协议。

    接入真实模型时，只需按需覆写对应方法（如仅在 kine-smoodi 环境实现
    extract_persona / generate_factual，或在 kine-mdm 环境实现 abduct / intervene_and_predict）。
    """

    def __init__(self, worker_name: str = "demo_isolated_worker") -> None:
        self.worker_name = worker_name
        self.imu = MockIMUReconstructor()
        self.per = MockPersonalizedGenerator()
        self.cf = MockCounterfactualEngine()

    def handle_reconstruct(self, body: Dict[str, Any]) -> Dict[str, Any]:
        imu_seq = IMUSequence(
            source_name=str(body.get("source_name", "worker_imu")),
            fps=int(body.get("fps", 60)),
            sensor_names=list(body.get("sensor_names", [])),
            acceleration=decode_ndarray(body.get("acceleration_b64")),
            orientation=decode_ndarray(body.get("orientation_b64")),
            metadata=dict(body.get("metadata", {})),
        )
        motion = self.imu.reconstruct(imu_seq)
        return {"motion": serialize_motion(motion)}

    def handle_extract_persona(self, body: Dict[str, Any]) -> Dict[str, Any]:
        ref_motion = deserialize_motion(body["reference_motion"])
        profile = self.per.extract_persona(
            reference_motion=ref_motion,
            persona_id=str(body["persona_id"]),
            label=str(body.get("label", body["persona_id"])),
            description=str(body.get("description", "")),
        )
        return {"persona": serialize_persona(profile, include_ref=False)}

    def handle_generate_factual(self, body: Dict[str, Any]) -> Dict[str, Any]:
        persona = deserialize_persona(body["persona"])
        motion, latent_state = self.per.generate_factual(
            prompt=str(body.get("prompt", "walk forward")),
            persona=persona,
            duration_sec=float(body.get("duration_sec", 4.0)),
            seed=int(body.get("seed", 42)),
        )
        return {"motion": serialize_motion(motion), "latent_state": encode_json_safe(latent_state)}

    def handle_abduct(self, body: Dict[str, Any]) -> Dict[str, Any]:
        factual = deserialize_motion(body["factual_motion"])
        persona = deserialize_persona(body["persona"])
        latent_decoded = decode_json_safe(dict(body.get("latent_state", {})))
        abducted = self.cf.abduct(
            factual_motion=factual,
            prompt=str(body.get("prompt", "walk forward")),
            persona=persona,
            latent_state=latent_decoded,
        )
        # 序列化 PersonaProfile 与潜在的 ndarray（如 z_T）以便跨 HTTP 无损传递
        serializable = encode_json_safe(abducted)
        serializable["persona"] = serialize_persona(persona, include_ref=False)
        return {"abducted_state": serializable}

    def handle_intervene_and_predict(self, body: Dict[str, Any]) -> Dict[str, Any]:
        abducted = decode_json_safe(dict(body.get("abducted_state", {})))
        abducted["persona"] = deserialize_persona(abducted["persona"])
        iv_raw = body.get("intervention", {})
        intervention = InterventionSpec(
            kind=str(iv_raw.get("kind", "joint_constraint")),
            label=str(iv_raw.get("label", "")),
            target_persona_id=iv_raw.get("target_persona_id"),
            target_joint=str(iv_raw.get("target_joint", "left_knee")),
            strength=float(iv_raw.get("strength", 0.75)),
            edit_action=str(iv_raw.get("edit_action", "wave_right_hand")),
            obstacle_x=float(iv_raw.get("obstacle_x", 0.0)),
            obstacle_z=float(iv_raw.get("obstacle_z", 1.65)),
            obstacle_radius=float(iv_raw.get("obstacle_radius", 0.42)),
            quality_preset=str(iv_raw.get("quality_preset", "balanced")),
            dno_steps=int(iv_raw.get("dno_steps", 150)),
        )
        avail = {
            pid: deserialize_persona(p)
            for pid, p in body.get("available_personas", {}).items()
        }
        cf_motion, indices, obstacle = self.cf.intervene_and_predict(
            abducted_state=abducted,
            intervention=intervention,
            available_personas=avail,
        )
        return {
            "motion": serialize_motion(cf_motion),
            "intervened_joint_indices": indices,
            "obstacle": obstacle,
        }


def create_worker_handler(backend: DemoWorkerBackend):
    class WorkerHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json({"ok": True, "worker": backend.worker_name})
                return
            self._send_json({"error": f"未知路径: {self.path}"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            routes = {
                "/reconstruct": backend.handle_reconstruct,
                "/extract_persona": backend.handle_extract_persona,
                "/generate_factual": backend.handle_generate_factual,
                "/abduct": backend.handle_abduct,
                "/intervene_and_predict": backend.handle_intervene_and_predict,
            }
            fn = routes.get(self.path)
            if fn is None:
                self._send_json({"error": f"未知接口: {self.path}"}, HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > MAX_WORKER_BODY_BYTES:
                    raise ValueError(f"Worker 请求体超出上限 ({MAX_WORKER_BODY_BYTES // (1024 * 1024)} MB)")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                self._send_json(fn(body))
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[Worker:{backend.worker_name}] {fmt % args}", flush=True)

    return WorkerHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="KineCF 隔离环境模型 Worker 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8102)
    parser.add_argument("--name", default="demo_isolated_worker")
    parser.add_argument("--demo", action="store_true", help="以内置演示后端启动用于联调")
    args = parser.parse_args()

    backend = DemoWorkerBackend(worker_name=args.name)
    server = ThreadingHTTPServer((args.host, args.port), create_worker_handler(backend))
    print(f"Worker [{args.name}] 已监听 http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
