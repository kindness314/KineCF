# KineCF 真实模型接入与大创落地实施计划

本文档对应 [docs/ARCHITECTURE.md](./ARCHITECTURE.md) 确定的**双模式互补架构**（模式 A · 零样本级联 + 模式 B · 精调同底座），给出可直接执行的分阶段排期、环境隔离方案、人员分工、验收标准与风险兜底预案。

---

## 一、总体推进策略

- **原则 1（先保底、再冲优）**：优先打通 **模式 A（`PIP` + `SMooDi` + `DNO`）**，用 3 个核心开源模型实现全部 4 类反事实干预和单段 IMU 即传即用；随后再叠加 **模式 B（`SMooDi` 离线伪样本扩增 → `LoRA-MDM` + `DNO`）** 形成双模式切换与高含金量消融实验。
- **原则 2（环境彻底隔离）**：不将重型论文代码塞进同一个 Python 环境。主工作台 `app.py` 保持零重型依赖；各真实模型放进各自独立 `conda` 环境，通过本地轻量推理脚本（`subprocess`）或本地 HTTP Worker 与 `backend/adapters/` 通信。
- **原则 3（不自研硬件）**：前期全部用公开真实基准数据集（`DIP-IMU`、`PerMo`、`HumanML3D`）开发与评测；答辩需真人采集时，采用百元级成品 6-IMU（如 SlimeVR 6 点套件 / 维特智能蓝牙 IMU × 6）或借用校内动捕设备。

---

## 二、推荐隔离环境与本地目录规划

> 注意：以下 `third_party/`、`weights/` 与完整外部数据集均已在 `.gitignore` 中排除，**严禁提交进 Git**。

| Conda 环境名 | Python / PyTorch 建议 | 承载模块 | 本地源码与权重目录 |
|---|---|---|---|
| `kine-web` | Python 3.10+（无 Torch） | 主工作台 `app.py` + 插槽 2 (`HumanML3D`) + 单元测试 | 仓库根目录 |
| `kine-pip` | Linux / WSL2 + PyTorch | 插槽 1：`PIP` / `PNP` | `third_party/PIP/`、`weights/pip/`、`weights/smpl/` |
| `kine-smoodi` | Linux / WSL2 + CUDA | 插槽 3（模式 A）：`SMooDi`（MLD 底座）+ 可选 `SALAD` | `third_party/SMooDi/`、`weights/smoodi/` |
| `kine-mdm` | Linux / WSL2 + CUDA | 插槽 4：`DNO` + 插槽 3（模式 B）：`LoRA-MDM`（MDM 底座） | `third_party/DNO/`、`third_party/LoRA-MDM/`、`weights/mdm/`、`weights/lora_mdm/` |

---

## 三、分阶段实施排期（参考 8 周，可按大创节点缩放）

### Phase 0（第 1 周）：前置授权、算力与基准数据就绪

> 目标：把最容易卡人等待的外部审批与大文件下载一次性解决。

- [ ] **账号与模型授权**：用高校邮箱注册下载 **SMPL 模型文件**（`.pkl`，通常 1~2 天审核通过），放入本地 `weights/smpl/`。
- [ ] **算力落位**：准备 1 台 Linux / WSL2 GPU 机器（单卡 16~24GB 显存最佳，如 3090/4090；无本地卡可按需租用云端算力按小时调试）。
- [ ] **开源数据集准备**：
  - 下载 `DIP-IMU` 测试集（真实 6 颗 IMU 序列，用于插槽 1 实测）；
  - 下载 `PerMo`（PersonaBooth 开源多真人个性化动作）或 `HumanML3D` 子集（用于插槽 3/4 开发与评测）。
- [ ] **硬件决策（可选）**：确认是否用经费采购一套 6 点成品穿戴 IMU（如 SlimeVR 6 点 / 维特智能 9 轴 × 6）或联系校内实验室借用惯性动捕设备。

**验收标准 (M0)**：SMPL 权重到位；测试集样本能通过当前工作台“数据导入”页经插槽 2 正确渲染。

---

### Phase 1（第 2~4 周）：模式 A 零样本级联 MVP 落地（三线并行）

> 目标：仅接入 3 个核心真实模型（`PIP` + `SMooDi` + `DNO`），跑通 100% 真实推理全链路。

#### 支线 1 · 插槽 1 稀疏 IMU 重建（分支：`feat/imu-pip`）
- [ ] 在 `kine-pip` 环境中跑通 `Xinyu-Yi/PIP`（若 Windows 下 `rbdl` 编译困难，直接使用 WSL2 / Linux；前期亦可先验证纯网络姿态分支，再开启物理优化器）。
- [ ] 基于 [pip_imu_template.py](../backend/adapters/templates/pip_imu_template.py) 实现 `backend/adapters/pip_imu.py`（`mode = "real"`），完成 6-IMU 输入解析与 SMPL → 22 关节坐标转换。
- [ ] 核验坐标系一致性：**右手系、Y 轴朝上、米制、脚底贴合 `y = 0`**，确保重建骨架在工作台 3D 视口中朝向和比例正确。

#### 支线 2 · 模式 A 零样本个性化生成（分支：`feat/personalize-smoodi`）
- [ ] 在 `kine-smoodi` 环境中跑通 `neu-3dvi/SMooDi` 官方推理（备齐 MLD 预训练权重、SMooDi 风格适配器、CLIP、HumanML3D `Mean.npy`/`Std.npy`）。
- [ ] 基于 [smoodi_personalize_template.py](../backend/adapters/templates/smoodi_personalize_template.py) 实现 `backend/adapters/smoodi_personalize.py`：
  - `extract_persona()`：对插槽 2 输出的 `(T, 263)` 提取风格向量写入 `PersonaProfile.embedding`；
  - `generate_factual()`：固定 `seed` 采样初始噪声 `z_T`，输出 `(T, 263)` 并调用 `recover_from_ric_263` 还原 `(T, 22, 3)`；
  - 配套实现 `swap_persona`（锁定 `z_T` 与 `prompt`，仅替换目标个体风格向量）。

#### 支线 3 · 反事实物理约束推理引擎（分支：`feat/cf-dno`）
- [ ] 在 `kine-mdm` 环境中跑通 `korrawe/Diffusion-Noise-Optimization` 官方 Motion Editing 示例。
- [ ] 基于 [dno_counterfactual_template.py](../backend/adapters/templates/dno_counterfactual_template.py) 实现 `backend/adapters/dno_counterfactual.py`：
  - `abduct()`：锚定事实动作的 `(T, 263)` 特征与非干预关节掩码；
  - `intervene_and_predict()`：编写 3 个核心可微 Loss：
    1. `L_preserve`：非干预关节坐标保真损失（控制 `unintervened_drift_cm`）；
    2. `L_joint`：目标关节受限损失（如左膝最大屈曲角、右肩最高抬举高度、躯干前倾角，受 `strength` 控制）；
    3. `L_obstacle`：骨盆水平轨迹 `(x, z)` 对 `(obstacle_x, obstacle_z, obstacle_radius)` 的球体排斥损失；
  - 前期用上半身掩码 + 文本条件兜底 `text_edit`，并提供优化步数档位（快速预览 ~50 步 vs 精细 ~250 步）。

**阶段验收里程碑 (M1)**：
- `KINE_ENGINE_MODE=zeroshot_cascade` 下导入真实 `DIP-IMU` / `PerMo` 样本；
- 4 种干预（`swap_persona` / `text_edit` / `joint_constraint` / `trajectory_avoid`）均由真实模型完成推演；
- 单元测试全通过，且未配置 GPU 的队友电脑仍可无报错回退至 Mock 运行。

---

### Phase 2（第 5~6 周）：模式 B 精调同底座与双模式互补闭环

> 目标：落地“A 赋能 B”的学术亮点——用 `SMooDi` 伪样本扩增破解少样本冷启动，跑通 `LoRA-MDM + DNO` 同底座模式。

- [ ] **冷启动数据扩增脚本**（分支：`feat/personalize-lora-mdm`）：
  - 编写离线脚本，对 2~3 名代表受试者（单段参考动作）调用 `SMooDi` 搭配 15~20 条基础动作文本（走、跑、挥手、弯腰、转身、深蹲等），批量合成个性化伪动作集；
  - 使用该伪动作集在 `kine-mdm` 环境下微调各自轻量 `LoRA-MDM` 权重，保存至 `weights/lora_mdm/<persona_id>/lora.pt`。
- [ ] **模式 B 适配器接入**：
  - 基于 [lora_mdm_personalize_template.py](../backend/adapters/templates/lora_mdm_personalize_template.py) 实现 `backend/adapters/lora_mdm_personalize.py` 并注册为 `PERSONALIZE_ADAPTERS["lora_mdm"]`；
  - 与 `dno_counterfactual.py` 共享 MDM 初始噪声 `z_T`，实现同底座零跨模型漂移的反事实溯因与干预。
- [ ] **可选提质（有余力时）**：接入 `SALAD`（或 `MotionCLR`）专责模式 A 的 `text_edit`，进一步提升语义局部编辑速度与自然度。

**阶段验收里程碑 (M2)**：
- 前端工作台可在 **模式 A（零样本级联）** 与 **模式 B（精调同底座）** 之间一键实时切换对比；
- 调用日志准确展示两种模式的真实适配器与耗时。

---

### Phase 3（第 7~8 周）：真人采集（可选）、系统评测与答辩交付

- [ ] **真人 6-IMU 采集演示（可选加分）**：
  - 编写约 50 行 T-pose 3 秒静态标定脚本，将成品 6-IMU 数据转为标准 `IMUSequence` CSV，录制 2~3 名团队成员步行/慢跑样本用于答辩现场演示。
- [ ] **三组核心定量实验**（直接复用 `pipeline.py` 的 3D 实测指标并补充脚滑步率）：
  1. **双模式对比实验**：模式 A vs 模式 B 在 4 类干预下的 `intervened_mean_disp_cm`、`unintervened_drift_cm`、`root_xz_delta_cm` 与推理延迟 `latency_ms`；
  2. **冷启动消融实验**：单段真数据直训 `LoRA-MDM` vs `SMooDi` 伪样本扩增后训 `LoRA-MDM` 的跨动作泛化与风格保持对比；
  3. **单变量可控性验证**：改变干预强度（`0.25 / 0.50 / 0.75 / 1.0`），绘制受干预关节位移单调响应曲线与非干预关节漂移曲线。
- [ ] **答辩稳定性保障**：
  - 录制高清双 3D 对比演示视频作为备份；
  - 对典型演示组合增加本地结果缓存选项，确保答辩现场断网或算力波动时秒级流畅演示。

---

## 四、建议团队分工（3~4 人并行方案）

| 角色 | 认领模块与分支 | 核心交付物 |
|---|---|---|
| **成员 A（感知与数据）** | 插槽 1 (`feat/imu-pip`) + 数据集/标定 | SMPL 授权、`DIP-IMU`/`PerMo` 整理、`pip_imu.py`、（可选）成品 6-IMU 标定采集脚本 |
| **成员 B（模式 A 生成）** | 插槽 3 模式 A (`feat/personalize-smoodi`) | `smoodi_personalize.py`、`swap_persona` 换人反事实、离线伪样本扩增脚本、（可选）`SALAD` |
| **成员 C（反事实与模式 B）** | 插槽 4 (`feat/cf-dno`) + 模式 B (`feat/personalize-lora-mdm`) | `dno_counterfactual.py` 物理约束 Loss、`lora_mdm_personalize.py`、定量对比与消融实验 |
| **成员 D（平台与集成，可兼任）** | 本地 Worker 桥接 + 前端增强 + 文档 | 各独立环境 HTTP/subprocess 桥接封装、前端进度与步数档位交互、开题/结题报告与答辩 PPT |

---

## 五、主要风险与应对预案

| 风险点 | 影响 | 应对措施 |
|---|---|---|
| 三个模型 PyTorch / NumPy / `smplx` 版本冲突 | 环境无法共存 | 严格采用独立 `conda` 环境 + 本地 Worker 桥接，绝不混装 |
| Windows 下 `PIP` 的 `rbdl` 编译失败 | 插槽 1 卡住 | 统一在 WSL2 / Linux 下运行 `kine-pip`，或升级采用 `PNP` / 纯神经分支先行 |
| `DNO` 单次优化 20~50 秒显得答辩卡顿 | 现场演示体验差 | 前端提供“快速预览 50 步 / 精细 250 步”档位 + 典型用例结果缓存 + 录屏备份 |
| 单卡显存不足（12GB 及以下）同时跑 MLD + MDM | 级联推理 OOM | `SMooDi` 输出 `(T, 263)` 后将模型迁至 CPU 并 `torch.cuda.empty_cache()`，再唤醒 `DNO` |
| 现场无 GPU 或服务器断网 | 无法演示 | 仓库默认保留零 GPU Mock 回退 + 预跑好的真实 `.npy` 对比结果回放 |
