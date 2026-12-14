"""隔离环境本地/远程模型 Worker HTTP 桥接适配器（零第三方依赖）。

用于彻底解决 PIP / SMooDi(MLD) / LoRA-MDM & DNO(MDM) 之间的 PyTorch / NumPy / rbdl
依赖冲突，同时也支持通过 SSH 端口转发将本地无 GPU 笔记本工作台直连至云端 GPU 服务器。

启用方式（任选需要的插槽，未设置的插槽自动保持本地/Mock）：
    $env:KINE_WORKER_IMU_URL="http://127.0.0.1:8101"
    $env:KINE_WORKER_SMOODI_URL="http://127.0.0.1:8102"
    $env:KINE_WORKER_DNO_URL="http://127.0.0.1:8103"
    $env:KINE_WORKER_LORA_URL="http://127.0.0.1:8104"
    $env:KINE_WORKER_SALAD_URL="http://127.0.0.1:8105"
"""

from __future__ import annotations

import base64
import io
import json
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from backend.adapters.base import (
    BaseCounterfactualEngine,
    BaseIMUReconstructor,
    BasePersonalizedGenerator,
)
from backend.schemas import (
    IMUSequence,
    InterventionSpec,
    MotionSequence,
    PersonaProfile,
)


def encode_ndarray(arr: Optional[np.ndarray]) -> Optional[str]:
    """将 numpy 数组无损编码为 Base64(.npy) 字符串。"""
    if arr is None:
        return None
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr), allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_ndarray(b64_text: Optional[str]) -> Optional[np.ndarray]:
    """将 Base64(.npy) 字符串无损解码为 numpy 数组。"""
    if not b64_text:
        return None
    raw = base64.b64decode(b64_text)
    return np.load(io.BytesIO(raw), allow_pickle=False)


def encode_json_safe(obj: Any) -> Any:
    """递归将任意 dict/list/ndarray（如扩散潜噪声 z_T）无损编码为可 JSON 传输对象。"""
    if isinstance(obj, np.ndarray):
        return {"__kine_ndarray_b64__": encode_ndarray(obj)}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            encoded = encode_json_safe(v)
            if encoded is not _SKIP_SENTINEL:
                out[str(k)] = encoded
        return out
    if isinstance(obj, (list, tuple)):
        items = [encode_json_safe(v) for v in obj]
        return [x for x in items if x is not _SKIP_SENTINEL]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    # 跳过非基础类型（如 Python 对象引用），由上层显式字段传递
    return _SKIP_SENTINEL


def decode_json_safe(obj: Any) -> Any:
    """递归还原由 encode_json_safe 编码的 ndarray 与嵌套结构。"""
    if isinstance(obj, dict):
        if len(obj) == 1 and "__kine_ndarray_b64__" in obj:
            return decode_ndarray(obj["__kine_ndarray_b64__"])
        return {k: decode_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [decode_json_safe(v) for v in obj]
    return obj


_SKIP_SENTINEL = object()


def serialize_motion(motion: MotionSequence) -> Dict[str, Any]:
    return {
        "fps": int(motion.fps),
        "joint_positions_b64": encode_ndarray(motion.joint_positions),
        "smpl_poses_b64": encode_ndarray(motion.smpl_poses),
        "humanml3d_features_b64": encode_ndarray(motion.humanml3d_features),
        "metadata": motion.metadata,
    }


def deserialize_motion(obj: Dict[str, Any]) -> MotionSequence:
    joints = decode_ndarray(obj.get("joint_positions_b64"))
    if joints is None:
        raise ValueError("Worker 返回结果缺少 joint_positions_b64")
    return MotionSequence(
        fps=int(obj.get("fps", 20)),
        joint_positions=np.asarray(joints, dtype=np.float64),
        smpl_poses=decode_ndarray(obj.get("smpl_poses_b64")),
        humanml3d_features=decode_ndarray(obj.get("humanml3d_features_b64")),
        metadata=dict(obj.get("metadata", {})),
    )


def serialize_persona(persona: PersonaProfile, include_ref: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "persona_id": persona.persona_id,
        "label": persona.label,
        "description": persona.description,
        "source_type": persona.source_type,
        "traits": persona.traits,
        "embedding": persona.embedding,
        "lora_weights_path": persona.lora_weights_path,
    }
    if include_ref and persona.reference_motion is not None:
        out["reference_motion"] = serialize_motion(persona.reference_motion)
    return out


def deserialize_persona(
    obj: Dict[str, Any],
    fallback_ref: Optional[MotionSequence] = None,
) -> PersonaProfile:
    ref = fallback_ref
    if obj.get("reference_motion"):
        ref = deserialize_motion(obj["reference_motion"])
    return PersonaProfile(
        persona_id=str(obj["persona_id"]),
        label=str(obj.get("label", obj["persona_id"])),
        description=str(obj.get("description", "")),
        source_type=str(obj.get("source_type", "imu_upload")),
        traits=dict(obj.get("traits", {})),
        embedding=obj.get("embedding"),
        lora_weights_path=obj.get("lora_weights_path"),
        reference_motion=ref,
    )


class WorkerHTTPClient:
    """极简 JSON HTTP 客户端，负责与隔离 conda 环境内的模型 Worker 通信。"""

    def __init__(self, base_url: str, timeout_sec: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_sec = float(timeout_sec)

    def post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Worker HTTP {exc.code} ({url}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"无法连接模型 Worker ({url}): {exc.reason}") from exc

    def health(self) -> Dict[str, Any]:
        url = f"{self.base_url}/health"
        with urllib.request.urlopen(url, timeout=5.0) as resp:
            return json.loads(resp.read().decode("utf-8"))


class RemoteIMUReconstructor(BaseIMUReconstructor):
    mode = "real"

    def __init__(
        self,
        base_url: str,
        adapter_name: str = "remote_imu_worker",
        paper_ref: str = "PIP / PNP (Isolated Worker)",
        timeout_sec: float = 120.0,
    ) -> None:
        self.client = WorkerHTTPClient(base_url, timeout_sec=timeout_sec)
        self.name = adapter_name
        self.paper_ref = paper_ref
        self.description = f"经由隔离 Worker ({base_url}) 调用真实稀疏 6-IMU 重建模型"

    def reconstruct(self, imu_seq: IMUSequence) -> MotionSequence:
        res = self.client.post_json(
            "/reconstruct",
            {
                "source_name": imu_seq.source_name,
                "fps": int(imu_seq.fps),
                "sensor_names": imu_seq.sensor_names,
                "acceleration_b64": encode_ndarray(imu_seq.acceleration),
                "orientation_b64": encode_ndarray(imu_seq.orientation),
                "metadata": imu_seq.metadata,
            },
        )
        return deserialize_motion(res["motion"])


class RemotePersonalizedGenerator(BasePersonalizedGenerator):
    mode = "real"

    def __init__(
        self,
        base_url: str,
        adapter_name: str = "remote_personalize_worker",
        paper_ref: str = "SMooDi / LoRA-MDM (Isolated Worker)",
        timeout_sec: float = 180.0,
    ) -> None:
        self.client = WorkerHTTPClient(base_url, timeout_sec=timeout_sec)
        self.name = adapter_name
        self.paper_ref = paper_ref
        self.description = f"经由隔离 Worker ({base_url}) 调用真实个性化运动生成模型"

    def extract_persona(
        self,
        reference_motion: MotionSequence,
        persona_id: str,
        label: str,
        description: str = "",
    ) -> PersonaProfile:
        res = self.client.post_json(
            "/extract_persona",
            {
                "reference_motion": serialize_motion(reference_motion),
                "persona_id": persona_id,
                "label": label,
                "description": description,
            },
        )
        return deserialize_persona(res["persona"], fallback_ref=reference_motion)

    def generate_factual(
        self,
        prompt: str,
        persona: PersonaProfile,
        duration_sec: float = 4.0,
        seed: int = 42,
    ) -> Tuple[MotionSequence, Dict[str, Any]]:
        res = self.client.post_json(
            "/generate_factual",
            {
                "prompt": prompt,
                "persona": serialize_persona(persona, include_ref=True),
                "duration_sec": float(duration_sec),
                "seed": int(seed),
            },
        )
        motion = deserialize_motion(res["motion"])
        latent_state = decode_json_safe(dict(res.get("latent_state", {})))
        return motion, latent_state


class RemoteCounterfactualEngine(BaseCounterfactualEngine):
    mode = "real"

    def __init__(
        self,
        base_url: str,
        adapter_name: str = "remote_cf_worker",
        paper_ref: str = "DNO / SALAD / MotionCLR (Isolated Worker)",
        timeout_sec: float = 240.0,
    ) -> None:
        self.client = WorkerHTTPClient(base_url, timeout_sec=timeout_sec)
        self.name = adapter_name
        self.paper_ref = paper_ref
        self.description = f"经由隔离 Worker ({base_url}) 调用真实反事实推理引擎"

    def abduct(
        self,
        factual_motion: MotionSequence,
        prompt: str,
        persona: PersonaProfile,
        latent_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        # 无损保留 latent_state 中的 ndarray（如扩散初始噪声 z_T），同时跳过不可序列化对象
        safe_latent = encode_json_safe(latent_state)
        res = self.client.post_json(
            "/abduct",
            {
                "factual_motion": serialize_motion(factual_motion),
                "prompt": prompt,
                "persona": serialize_persona(persona, include_ref=False),
                "latent_state": safe_latent,
            },
        )
        return dict(res.get("abducted_state", {}))

    def intervene_and_predict(
        self,
        abducted_state: Dict[str, Any],
        intervention: InterventionSpec,
        available_personas: Dict[str, PersonaProfile],
    ) -> Tuple[MotionSequence, List[int], Optional[Dict[str, float]]]:
        res = self.client.post_json(
            "/intervene_and_predict",
            {
                "abducted_state": encode_json_safe(abducted_state),
                "intervention": {
                    "kind": intervention.kind,
                    "label": intervention.label,
                    "target_persona_id": intervention.target_persona_id,
                    "target_joint": intervention.target_joint,
                    "strength": intervention.strength,
                    "edit_action": intervention.edit_action,
                    "obstacle_x": intervention.obstacle_x,
                    "obstacle_z": intervention.obstacle_z,
                    "obstacle_radius": intervention.obstacle_radius,
                    "quality_preset": intervention.quality_preset,
                    "dno_steps": intervention.dno_steps,
                },
                "available_personas": {
                    pid: serialize_persona(p, include_ref=False)
                    for pid, p in available_personas.items()
                },
            },
        )
        cf_motion = deserialize_motion(res["motion"])
        indices = [int(i) for i in res.get("intervened_joint_indices", [])]
        obstacle = res.get("obstacle")
        return cf_motion, indices, obstacle
