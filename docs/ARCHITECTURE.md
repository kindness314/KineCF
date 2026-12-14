# KineCF 双模式互补系统架构设计

本文档定义 `KineCF` 的**双模式互补引擎架构**，将两类主流运动扩散技术路线（MLD 潜空间风格化路线与 MDM 动作空间优化路线）统一于已实装的 **HumanML3D (22 关节 / 263 维)** 标准中间表示之上，覆盖全部 4 类反事实干预并支持消融对比实验。

---

## 一、设计动机：为什么需要双模式互补？

系统共定义了 4 类单变量反事实干预（见 `backend/schemas.py` 中的 `InterventionSpec`），叠加现场采集单段稀疏 6-IMU 数据建档的需求：

| 场景 / 干预类型 | 纯 MLD 路线 (`SMooDi` + `SALAD/MotionCLR`) | 纯 MDM 路线 (`LoRA-MDM` + `DNO`) | 双模式互补架构 |
|---|---|---|---|
| 单段 6-IMU 实时零样本建档 | 秒级免重训 | 需多段动作离线训 LoRA | **秒级即用 + 离线可精调** |
| `swap_persona`（个体风格切换） | 锁 $z_T$ 换风格向量，零样本高保真 | 需双方均具备预训练 LoRA | **双模式全支持** |
| `text_edit`（局部指令替换） | 注意力局部操控，语义自然 | 掩码噪声优化可用，耗时较长 | **按模式择优路由** |
| `joint_constraint`（关节角度/部位受限） | 文本/注意力难以定量控制受限幅度 | 解析关节 Loss 梯度优化，定量精准 | **统一由 DNO 支撑** |
| `trajectory_avoid`（定点坐标障碍规避） | 难以严格避开指定 `(x, z, r)` 球体 | 障碍物排斥距离 Loss 精准绕行 | **统一由 DNO 支撑** |

两条路线虽然底层扩散空间不同（MLD 潜变量 vs MDM 原始特征序列），但输入输出完全共享 **插槽 1（`PIP/PNP`）** 与 **插槽 2（`HumanML3D 263 维`）**，因此在 263 维表示层具备天然的互补与级联条件。

---

## 二、双模式定义与数据流

### 模式 A：`zeroshot_cascade`（零样本级联互补模式 · 默认主力）

面向**现场上传任意单段 6-IMU 或动捕文件**的即传即用场景，无需为新受试者单独训练 LoRA：

```text
6-IMU / 开源动捕 ──► [01_imu: PIP/PNP] ──► [02_format: HumanML3D (T, 263)]
                                                    │
                                                    ▼
                                [03_personalize: SMooDi (MLD 底座)]
                                 零样本提取 style_emb + 生成事实动作 M_factual
                                                    │
                 ┌──────────────────────────────────┴──────────────────────────────────┐
                 ▼ (语义 / 风格反事实)                                                  ▼ (物理 / 几何硬约束反事实)
  swap_persona ──► SMooDi 锁 z_T 替换目标 style_emb                       joint_constraint ──► DNO (保真 Loss + 关节受限 Loss)
  text_edit    ──► SALAD / MotionCLR (局部注意力编辑)                     trajectory_avoid ──► DNO (保真 Loss + 障碍斥力 Loss)
```

- **最小落地模型集**：仅需接入 **`PIP/PNP` + `SMooDi` + `DNO`**（`text_edit` 初期亦可由 DNO 局部掩码兜底，后期接入 `SALAD/MotionCLR` 提速与提质），即可 100% 跑通全平台 4 类干预。
- **跨模型防漂移策略**：`SMooDi` 输出的 `(T, 263)` 送入 `DNO` 时，在目标函数中加大非干预关节的 `L_preserve(M_cf, M_factual)` 权重，并用系统内置实测指标 `unintervened_drift_cm` 量化监控。

---

### 模式 B：`lora_unified`（精调同底座高保真模式 · 学术冲优与对比组）

面向**已注册深度画像的受试者**，解决跨模型分布偏移问题，并利用模式 A 的 `SMooDi` 反向破解少样本 LoRA 冷启动难题：

```text
[离线建档 · 少样本冷启动扩增]
受试者 1~2 段 IMU ──► [SMooDi] + 15~20 条多样文本 ──► 合成多动作个性化伪数据集 ──► 微调 [LoRA-MDM] 权重
                                                                                     │
[在线推演 · 纯 MDM 单底座闭环]                                                         ▼
文本 + 个人 LoRA ──► [03_personalize: LoRA-MDM] 生成 M_factual 并锁定初始噪声 z_T
                                                    │
                                                    ▼
                     [04_counterfactual: DNO 在同一 LoRA-MDM 权重上直接优化 z_T]
                     (严格满足 Diff-SCM 溯因→干预→预测三步法，全 4 类干预同底座执行)
```

- **科研价值**：形成“**零样本风格先验扩增 → 轻量个性化适应 → 同底座扩散噪声优化反事实**”完整闭环，并可直接与模式 A 在同一套 3D 坐标量化指标（`intervened_mean_disp_cm`、`unintervened_drift_cm`、`root_xz_delta_cm`、`latency_ms`）下开展对比与消融实验。

---

## 三、分阶段实施路线

1. **阶段一（MVP 跑通模式 A）**：团队优先接入 `PIP/PNP`、`SMooDi`、`DNO` 三个真实适配器；默认零样本级联模式即可演示全套 4 种反事实干预与现场 IMU 上传。
2. **阶段二（完善模式 B 与对比实验）**：复用阶段一的 `SMooDi` 离线生成个性化伪样本，微调 `LoRA-MDM` 权重接入模式 B（并按需补充 `SALAD/MotionCLR` 增强模式 A 的 `text_edit`），在工作台内一键切换两种模式做定量对比。

---

## 四、工程与环境隔离约定

- **默认兜底**：当某模式绑定的真实适配器尚未接入（或运行于无 GPU 环境）时，注册表自动回退至 `Mock` 适配器，并在返回体 `routing_decision` 与 `pipeline_trace` 中如实标记 `fallback_to_mock: true` 及目标适配器名称，确保 `python app.py` 始终零 GPU 可启动。
- **环境变量切换**：
  - `KINE_ENGINE_MODE=zeroshot_cascade`（默认）或 `lora_unified`；
  - 仍兼容按单插槽覆盖（`IMU_ADAPTER_IMU`、`IMU_ADAPTER_PERSONALIZE`、`IMU_ADAPTER_COUNTERFACTUAL`）。
- **显存与依赖隔离**：若 `PIP`、`SMooDi`（MLD 栈）、`LoRA-MDM/DNO`（MDM 栈）存在 PyTorch/NumPy 依赖冲突，建议各自置于独立 conda 环境，通过本地子进程或轻量 HTTP Worker 暴露推理接口；主服务 `app.py` 保持零重型依赖。
