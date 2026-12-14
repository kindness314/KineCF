"""KineCF 自动化批量定量评测与消融实验导出脚本（CPU / GPU 通用）。

用途：
1. 覆盖双模式（zeroshot_cascade vs lora_unified）× 4 类反事实干预 × 强度扫描（0.25~1.0）；
2. 全部基于实测 (T, 22, 3) 坐标调用 backend/metrics.py 输出真实量化指标（零虚构）；
3. 自动导出 CSV、JSON 与可直接粘贴进开题/结题报告的 Markdown 汇总表。

用法：
    python scripts/run_benchmark.py
    python scripts/run_benchmark.py --out-dir results/exp_01 --modes zeroshot_cascade lora_unified
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.pipeline import MotionCounterfactualPipeline

BENCHMARK_CASES: List[Dict[str, Any]] = [
    {
        "case_id": "joint_left_knee",
        "prompt": "向前平稳行走四秒",
        "persona_id": "subject_a",
        "intervention": {"kind": "joint_constraint", "target_joint": "left_knee", "strength": 0.75},
    },
    {
        "case_id": "joint_right_shoulder",
        "prompt": "向前平稳行走四秒",
        "persona_id": "subject_a",
        "intervention": {"kind": "joint_constraint", "target_joint": "right_shoulder", "strength": 0.75},
    },
    {
        "case_id": "text_wave_hand",
        "prompt": "向前平稳行走四秒",
        "persona_id": "subject_a",
        "intervention": {"kind": "text_edit", "edit_action": "wave_right_hand", "strength": 0.85},
    },
    {
        "case_id": "swap_a_to_b",
        "prompt": "沿直线匀速慢跑",
        "persona_id": "subject_a",
        "intervention": {"kind": "swap_persona", "target_persona_id": "subject_b"},
    },
    {
        "case_id": "avoid_obstacle",
        "prompt": "向前平稳行走四秒",
        "persona_id": "subject_a",
        "intervention": {
            "kind": "trajectory_avoid",
            "obstacle_x": 0.0,
            "obstacle_z": 1.65,
            "obstacle_radius": 0.42,
            "strength": 0.85,
        },
    },
]

STRENGTH_SWEEP_VALUES = [0.25, 0.50, 0.75, 1.00]


def run_benchmark(
    modes: List[str],
    seed: int = 42,
    duration_sec: float = 4.0,
) -> Dict[str, Any]:
    pipeline = MotionCounterfactualPipeline(
        sample_imu_dir=ROOT_DIR / "data" / "sample_imu",
        sample_motion_dir=ROOT_DIR / "data" / "sample_motions",
    )

    rows: List[Dict[str, Any]] = []
    for mode_id in modes:
        for case in BENCHMARK_CASES:
            res = pipeline.run_counterfactual(
                prompt=case["prompt"],
                persona_id=case["persona_id"],
                intervention_payload=case["intervention"],
                duration_sec=duration_sec,
                seed=seed,
                engine_mode=mode_id,
                use_cache=False,
            )
            m = res.metrics
            cp = m["cf_physics"]
            kd = m["kinematic_deltas"]
            ob = m.get("obstacle_eval") or {}
            total_ms = round(sum(t.latency_ms for t in res.pipeline_trace), 2)

            rows.append({
                "engine_mode": mode_id,
                "case_id": case["case_id"],
                "intervention_kind": res.intervention.kind,
                "fallback_to_mock": res.routing_decision.get("fallback_to_mock", True),
                "target_cf": res.routing_decision.get("counterfactual_target", ""),
                "intervened_mean_cm": m["intervened_mean_disp_cm"],
                "intervened_peak_cm": m["intervened_peak_disp_cm"],
                "unintervened_drift_cm": m["unintervened_drift_cm"],
                "local_unintervened_drift_cm": m["local_unintervened_drift_cm"],
                "isolation_ratio": m["isolation_ratio"],
                "local_isolation_ratio": m["local_isolation_ratio"],
                "root_xz_delta_cm": m["root_xz_delta_cm"],
                "foot_skating_pct": cp["foot_skating_ratio_pct"],
                "max_penetration_cm": cp["max_ground_penetration_cm"],
                "bone_std_mm": cp["bone_length_std_mm"],
                "jerk_m_s3": cp["mean_jerk_m_s3"],
                "knee_flex_delta_deg": kd["left_knee_max_flex_delta_deg"],
                "avoidance_success": ob.get("avoidance_success", ""),
                "cf_clearance_cm": ob.get("cf_min_clearance_cm", ""),
                "latency_ms": total_ms,
            })

    # 单变量强度单调性扫描（以左膝受限为例）
    sweep_rows: List[Dict[str, Any]] = []
    for s in STRENGTH_SWEEP_VALUES:
        res = pipeline.run_counterfactual(
            prompt="向前平稳行走四秒",
            persona_id="subject_a",
            intervention_payload={"kind": "joint_constraint", "target_joint": "left_knee", "strength": s},
            duration_sec=duration_sec,
            seed=seed,
            engine_mode=modes[0],
            use_cache=False,
        )
        m = res.metrics
        sweep_rows.append({
            "strength": s,
            "intervened_mean_cm": m["intervened_mean_disp_cm"],
            "intervened_peak_cm": m["intervened_peak_disp_cm"],
            "unintervened_drift_cm": m["unintervened_drift_cm"],
            "isolation_ratio": m["isolation_ratio"],
            "left_knee_max_flex_deg": m["cf_physics"]["left_knee_max_flex_deg"],
            "knee_flex_delta_deg": m["kinematic_deltas"]["left_knee_max_flex_delta_deg"],
        })

    return {"seed": seed, "duration_sec": duration_sec, "modes": modes, "cases": rows, "strength_sweep": sweep_rows}


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        "# KineCF 定量评测与双模式对比报告",
        "",
        f"- 随机种子：`{report['seed']}`，序列时长：`{report['duration_sec']}s`",
        f"- 评测模式：`{', '.join(report['modes'])}`",
        "",
        "## 一、4 类反事实干预主实验结果",
        "",
        "| 模式 | 用例 | 目标引擎 | 干预均差 (cm) | 峰值 (cm) | 世界未干预漂移 (cm) | 局部未干预漂移 (cm) | 局部隔离度 | 脚滑步率 (%) | 骨长抖动 (mm) | 避障成功 | 耗时 (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in report["cases"]:
        mock_tag = " (Mock)" if r["fallback_to_mock"] else ""
        avoid_txt = "-" if r["avoidance_success"] == "" else ("是" if r["avoidance_success"] else "否")
        lines.append(
            f"| `{r['engine_mode']}` | `{r['case_id']}` | `{r['target_cf']}`{mock_tag} | "
            f"{r['intervened_mean_cm']:.2f} | {r['intervened_peak_cm']:.2f} | "
            f"{r['unintervened_drift_cm']:.2f} | {r['local_unintervened_drift_cm']:.2f} | "
            f"{r['local_isolation_ratio']:.1f}x | "
            f"{r['foot_skating_pct']:.1f} | {r['bone_std_mm']:.2f} | {avoid_txt} | {r['latency_ms']:.2f} |"
        )

    lines.extend([
        "",
        "## 二、单变量干预强度单调性扫描（左膝受限）",
        "",
        "| 干预强度 | 干预均差 (cm) | 峰值 (cm) | 未干预漂移 (cm) | 隔离度 | 反事实最大屈膝角 (°) | 屈膝角变化 (°) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for s in report["strength_sweep"]:
        lines.append(
            f"| {s['strength']:.2f} | {s['intervened_mean_cm']:.2f} | {s['intervened_peak_cm']:.2f} | "
            f"{s['unintervened_drift_cm']:.2f} | {s['isolation_ratio']:.1f}x | "
            f"{s['left_knee_max_flex_deg']:.1f} | {s['knee_flex_delta_deg']:+.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="KineCF 自动化批量定量评测脚本")
    parser.add_argument("--out-dir", default="results/latest", help="评测报告输出目录")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["zeroshot_cascade", "lora_unified"],
        help="要对比的推理模式列表",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duration", type=float, default=4.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = run_benchmark(modes=args.modes, seed=args.seed, duration_sec=args.duration)

    json_path = out_dir / "benchmark.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "benchmark_cases.csv"
    if report["cases"]:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(report["cases"][0].keys()))
            writer.writeheader()
            writer.writerows(report["cases"])

    md_path = out_dir / "benchmark_report.md"
    md_path.write_text(render_markdown_report(report), encoding="utf-8")

    print(f"评测完成，已输出至 {out_dir}:")
    print(f"  - {md_path}")
    print(f"  - {csv_path}")
    print(f"  - {json_path}")


if __name__ == "__main__":
    main()
