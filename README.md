# KineCF

**Text-Guided Personalized 3D Human Motion Generation & Counterfactual Reasoning Platform**  
基于文本引导的个性化三维人体运动生成与反事实推理实验平台

`KineCF`（**Kine**matics + **C**ounter**F**actual）将「稀疏 IMU 个体动作重建 → 标准运动表示桥接 → 文本引导个性化生成 → 单变量反事实推理」整条链路解耦为 **4 个可插拔算法插槽** 和一个 **零依赖交互式双 3D 视口工作台**。

---

## 核心特性

- **开箱即用的 WebGL 3D 对比工作台**：仅需 Python 3.10+ 与 `numpy`，零外部 CDN 依赖；内置原生 WebGL 雕塑感人体渲染引擎（含深钛灰机械关节、受干预关节发光外环、脚底实时软阴影）、Unity 风格 6-DoF 自由飞行摄像机（`WASD/QE` + 右键环顾 + 8 个常规机位预设）、双屏/同屏叠加对比、帧级时间轴及实测物理/解剖学指标对比表。
- **真实可逆的 HumanML3D (22 关节 / 263 维) 桥接器**：内置标准 263 维编码与 `recover_from_ric` 可逆解码（往返重建误差 `< 1e-4 m`），支持直接上传/预览外部 `.npy` / `.npz` 开源动捕文件。
- **双模式互补推理架构**：支持在工作台与 API 侧一键切换 **模式 A（`zeroshot_cascade` · 零样本级联：`SMooDi` + `SALAD/DNO`）** 与 **模式 B（`lora_unified` · 精调同底座：`LoRA-MDM` + `DNO`）**，按干预类型自动路由并记录完整调用链路，同时兼容无 GPU 时的 Mock 平滑回退。
- **清晰的算法插槽契约**：四大模块全部通过抽象基类（`backend/adapters/base.py`）隔离，支持通过环境变量一键在 `Mock` 演示内核与真实深度学习模型之间切换，各成员可并行开发互不阻塞。

---

## 系统架构与插槽状态

```text
6-IMU 传感器 (.csv/.json) ──► [01_imu] 稀疏姿态重建 (PIP / PNP / GlobalPose)
                                     │
开源动捕 (.npy/.npz) ────────────► [02_format] SMPL ↔ HumanML3D 263维桥接 (已实装)
                                     │
个体画像 + 文本指令 ────────────► [03_personalize] 个性化运动生成 (SMooDi / LoRA-MDM)
                                     │  (输出事实动作 Factual + 底层潜状态 z_T)
单变量干预条件 ─────────────────► [04_counterfactual] 溯因 → 干预 → 预测 (DNO / SALAD / MotionCLR)
                                     │
                                     ▼
                      双 3D 视口同步对比 & 逐关节实测位移评估
```

| 插槽编号 | 模块职责 | 当前默认实现 | 状态 | 推荐接入论文 |
|---|---|---|---|---|
| `01_imu` | 稀疏 6-IMU 三维姿态重建 | `MockIMUReconstructor` | `mock`（含模板） | `PIP` / `PNP` / `GlobalPose` |
| `02_format` | SMPL ↔ HumanML3D (22 关节 / 263 维) | `HumanML3DFormatConverter` | **`real`（已实装）** | `HumanML3D` (CVPR 2022) |
| `03_personalize` | 文本引导个性化运动生成 | `MockPersonalizedGenerator` | `mock`（含模板） | `SMooDi` / `LoRA-MDM` / `PersonaBooth` |
| `04_counterfactual` | 反事实推理引擎（溯因 / 干预 / 预测） | `MockCounterfactualEngine` | `mock`（含模板） | `DNO` / `MotionCLR` / `SALAD` / `Diff-SCM` |

完整调研文献清单见 [docs/PAPERS.md](./docs/PAPERS.md)，双模式互补架构设计见 [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)，真实模型分阶段接入与分工计划见 [docs/PLAN.md](./docs/PLAN.md)。

---

## 快速开始

### 1. 安装基础依赖并启动工作台（无需 GPU）

```bash
git clone https://github.com/kindness314/KineCF.git
cd KineCF
pip install -r requirements-shell.txt
python app.py
```

启动后浏览器访问：`http://127.0.0.1:8000`（自定义端口：`python app.py --port 8080`）。

### 2. 运行自动化测试

```bash
python -m unittest discover -s tests -v
```

### 3. 切换真实算法适配器

将某插槽替换为真实模型后（详见 [CONTRIBUTING.md](./CONTRIBUTING.md)），无需改动前端与 `app.py`，通过环境变量切换即可：

```powershell
# PowerShell（支持按双模式预设切换，或按单插槽精细覆盖）
$env:KINE_ENGINE_MODE="zeroshot_cascade"   # 或 "lora_unified"
$env:IMU_ADAPTER_IMU="pip"
$env:IMU_ADAPTER_PERSONALIZE="smoodi"
$env:IMU_ADAPTER_COUNTERFACTUAL="dno"
python app.py
```

```bash
# Linux / macOS
KINE_ENGINE_MODE=zeroshot_cascade IMU_ADAPTER_IMU=pip IMU_ADAPTER_PERSONALIZE=smoodi IMU_ADAPTER_COUNTERFACTUAL=dno python app.py
```

---

## 目录结构

```text
KineCF/
├── app.py                                # 零依赖 HTTP API 与静态前端服务入口
├── pyproject.toml                        # 项目元信息与代码风格配置
├── requirements-shell.txt                # 演示壳与格式桥接最小依赖
├── requirements-ml.txt                   # 深度学习模型阶段参考依赖
├── CONTRIBUTING.md                       # 团队协作、分支管理与真实模型接入规范
├── docs/
│   ├── ARCHITECTURE.md                   # 双模式互补架构设计与分阶段落地路线
│   ├── PAPERS.md                         # 核心调研论文索引与技术选型建议
│   └── PLAN.md                           # 真实模型分阶段接入、分工与验收计划
├── backend/
│   ├── schemas.py                        # 统一数据协议（IMUSequence / MotionSequence / PersonaProfile）
│   ├── metrics.py                        # 物理合理性（脚滑步/穿透/骨长/Jerk）与反事实隔离度/解剖角实测评测
│   ├── imu_calibration.py                # 6-IMU 多格式解析（CSV/JSON/NPZ）与标准 T-pose 静态标定
│   ├── pipeline.py                       # 核心双模式流水线编排、结果缓存与 263 维导出
│   ├── registry.py                       # 双模式引擎与算法插槽注册表（支持隔离环境 Worker 挂载）
│   └── adapters/
│       ├── base.py                       # 四大模块抽象基类契约
│       ├── humanml3d_format.py           # [插槽 2 · real] HumanML3D 263 维编解码与 .npy/.npz 加载
│       ├── worker_client.py              # 隔离 Conda 环境 HTTP 模型 Worker 客户端适配器
│       ├── kinematics.py                 # 仅 Mock 使用的程序化 22 关节运动学内核
│       ├── mock_imu.py                   # [插槽 1 · mock]
│       ├── mock_personalize.py           # [插槽 3 · mock]
│       ├── mock_counterfactual.py        # [插槽 4 · mock]
│       └── templates/                    # 各方向真实模型接入模板（PIP / SMooDi / LoRA-MDM / DNO）
├── scripts/
│   ├── worker_server_template.py         # 隔离 Conda 环境零依赖模型 Worker 服务端模板
│   └── run_benchmark.py                  # 双模式与单变量强度扫描批量定量评测脚本（导出 MD/CSV/JSON）
├── data/
│   ├── sample_imu/                       # 内置 6-IMU 示例 CSV
│   └── sample_motions/                   # 内置 HumanML3D (.npy) 与 SMPL (.npz) 示例动捕文件
├── tests/
│   └── test_pipeline.py                  # 格式往返精度、动捕解析与反事实流水线单元测试
└── web/                                  # 浅色科研工作台前端（原生 HTML/CSS/JS + 零依赖 WebGL 3D 引擎 viewer3d.js）
```

---

## HTTP API 约定

| 接口 | 方法 | 说明 |
|---|---|---|
| `/api/health` | `GET` | 服务健康检查 |
| `/api/status` | `GET` | 返回四大插槽运行模式、双模式引擎配置、已注册个体画像、示例数据文件清单 |
| `/api/mode` | `POST` | 切换当前默认推理模式（`zeroshot_cascade` / `lora_unified`） |
| `/api/counterfactual` | `POST` | 执行事实生成 + 单变量反事实推演（支持按次指定 `engine_mode` 与 `quality_preset`），返回双 22 关节序列、路由决策、物理/解剖指标与调用日志 |
| `/api/export/motion` | `GET` | 导出最近一次推演的事实/反事实序列（`?target=counterfactual&format=npy` 导出标准 263 维 `.npy`，或 `format=json` 导出完整评测报告） |
| `/api/imu/upload` | `POST` | 上传 6-IMU CSV/JSON 数据，执行重建并注册个体画像 |
| `/api/imu/load-sample` | `POST` | 加载 `data/sample_imu/` 下指定示例文件 |
| `/api/motion/upload` | `POST` | 上传 `.npy`/`.npz`（Base64）动捕文件，经 HumanML3D 桥接解码并注册画像 |
| `/api/motion/load-sample` | `POST` | 加载 `data/sample_motions/` 下指定示例动捕文件 |

---

## 协作指南

欢迎团队成员按插槽并行开发，提交代码前请务必阅读 [CONTRIBUTING.md](./CONTRIBUTING.md)。
