"""大创项目演示壳一键启动入口（零第三方 Web 框架依赖）。

用法：
    python app.py
    python app.py --port 8000

启动后浏览器访问：http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

from backend.pipeline import MotionCounterfactualPipeline

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
SAMPLE_IMU_DIR = ROOT_DIR / "data" / "sample_imu"
SAMPLE_MOTION_DIR = ROOT_DIR / "data" / "sample_motions"
MAX_BODY_BYTES = 32 * 1024 * 1024  # 32 MB 上传上限


def create_handler(pipeline: MotionCounterfactualPipeline):
    class DemoRequestHandler(BaseHTTPRequestHandler):
        server_version = "KineCF/0.2"

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError(f"请求体过大（上限 {MAX_BODY_BYTES // (1024 * 1024)} MB）")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def _serve_static(self, rel_path: str) -> None:
            if rel_path in ("", "/"):
                rel_path = "/index.html"
            target = (WEB_DIR / rel_path.lstrip("/")).resolve()
            if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
                self._send_json({"error": f"静态资源不存在: {rel_path}"}, HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(target))
            if target.suffix == ".js":
                ctype = "application/javascript; charset=utf-8"
            elif target.suffix == ".css":
                ctype = "text/css; charset=utf-8"
            elif target.suffix == ".html":
                ctype = "text/html; charset=utf-8"
            elif not ctype:
                ctype = "application/octet-stream"

            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/status":
                self._send_json(pipeline.get_system_status())
                return
            if parsed.path == "/api/health":
                self._send_json({"ok": True})
                return
            if parsed.path == "/api/export/motion":
                qs = parse_qs(parsed.query)
                target = (qs.get("target") or ["counterfactual"])[0]
                fmt = (qs.get("format") or ["npy"])[0]
                result_id = (qs.get("result_id") or [None])[0]
                try:
                    raw, fname, ctype = pipeline.export_last_motion(
                        target=target, fmt=fmt, result_id=result_id
                    )
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(raw)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                except Exception as exc:
                    traceback.print_exc()
                    self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._serve_static(parsed.path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/mode":
                    body = self._read_json_body()
                    mode_id = str(body.get("engine_mode", "")).strip()
                    status_payload = pipeline.set_engine_mode(mode_id)
                    self._send_json(status_payload)
                    return

                if parsed.path == "/api/counterfactual":
                    body = self._read_json_body()
                    result = pipeline.run_counterfactual(
                        prompt=str(body.get("prompt", "向前平稳行走")),
                        persona_id=str(body.get("persona_id", "subject_a")),
                        intervention_payload=body.get("intervention", {}),
                        duration_sec=float(body.get("duration_sec", 4.0)),
                        seed=int(body.get("seed", 42)),
                        engine_mode=body.get("engine_mode"),
                    )
                    self._send_json(result.to_payload())
                    return

                if parsed.path == "/api/imu/upload":
                    body = self._read_json_body()
                    filename = str(body.get("filename", "uploaded_imu.csv"))
                    if "content_b64" in body:
                        raw_bytes = base64.b64decode(str(body.get("content_b64", "")))
                    else:
                        raw_bytes = str(body.get("content", "")).encode("utf-8")
                    label = body.get("label")
                    apply_calib = bool(body.get("apply_tpose_calib", False))
                    res = pipeline.ingest_imu_file(
                        filename=filename,
                        raw_bytes=raw_bytes,
                        label=label,
                        apply_tpose_calib=apply_calib,
                    )
                    self._send_json(res)
                    return

                if parsed.path == "/api/imu/load-sample":
                    body = self._read_json_body()
                    sample_name = Path(str(body.get("filename", ""))).name
                    sample_path = (SAMPLE_IMU_DIR / sample_name).resolve()
                    if not str(sample_path).startswith(str(SAMPLE_IMU_DIR.resolve())) or not sample_path.is_file():
                        self._send_json({"error": f"示例 IMU 文件不存在: {sample_name}"}, HTTPStatus.NOT_FOUND)
                        return
                    res = pipeline.ingest_imu_file(
                        filename=sample_path.name,
                        raw_bytes=sample_path.read_bytes(),
                        label=sample_path.stem,
                        apply_tpose_calib=bool(body.get("apply_tpose_calib", False)),
                    )
                    self._send_json(res)
                    return

                if parsed.path == "/api/motion/upload":
                    body = self._read_json_body()
                    filename = str(body.get("filename", "uploaded_motion.npy"))
                    b64 = str(body.get("content_b64", ""))
                    raw_bytes = base64.b64decode(b64)
                    label = body.get("label")
                    fps = int(body.get("fps", 20))
                    apply_calib = bool(body.get("apply_tpose_calib", False))
                    res = pipeline.ingest_motion_file(
                        filename=filename,
                        raw_bytes=raw_bytes,
                        label=label,
                        fps=fps,
                        apply_tpose_calib=apply_calib,
                    )
                    self._send_json(res)
                    return

                if parsed.path == "/api/motion/load-sample":
                    body = self._read_json_body()
                    sample_name = Path(str(body.get("filename", ""))).name
                    sample_path = (SAMPLE_MOTION_DIR / sample_name).resolve()
                    if not str(sample_path).startswith(str(SAMPLE_MOTION_DIR.resolve())) or not sample_path.is_file():
                        self._send_json({"error": f"示例动捕文件不存在: {sample_name}"}, HTTPStatus.NOT_FOUND)
                        return
                    res = pipeline.ingest_motion_file(
                        filename=sample_path.name,
                        raw_bytes=sample_path.read_bytes(),
                        label=sample_path.stem,
                    )
                    self._send_json(res)
                    return

                self._send_json({"error": f"未知接口路径: {parsed.path}"}, HTTPStatus.NOT_FOUND)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[API] {self.address_string()} - {fmt % args}", flush=True)

    return DemoRequestHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="KineCF · 个性化运动生成与反事实推理工作台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    args = parser.parse_args()

    pipeline = MotionCounterfactualPipeline(
        sample_imu_dir=SAMPLE_IMU_DIR,
        sample_motion_dir=SAMPLE_MOTION_DIR,
    )
    server = ThreadingHTTPServer((args.host, args.port), create_handler(pipeline))
    print(f"演示工作台已启动: http://{args.host}:{args.port}", flush=True)
    print("按 Ctrl+C 停止服务。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务...", flush=True)
        server.server_close()


if __name__ == "__main__":
    main()
