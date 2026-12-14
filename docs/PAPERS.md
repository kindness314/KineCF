# KineCF 核心调研文献与技术选型建议

本清单按系统 4 大模块整理了与「稀疏 IMU 重建 → 文本引导个性化运动生成 → 反事实推理与编辑」直接相关的核心论文及官方开源仓库，供团队成员选型与撰写技术报告参考。

---

## 一、插槽 1：稀疏 6-IMU 三维人体姿态重建

| 论文 | 会议 / 年份 | 核心特点 | 官方仓库 / 主页 | 选型定位 |
|---|---|---|---|---|
| **TransPose** | SIGGRAPH 2021 | 6 颗 IMU 实时全身姿态与位移估计奠基作 | [Xinyu-Yi/TransPose](https://github.com/Xinyu-Yi/TransPose) | 经典基线 |
| **PIP** (Physical Inertial Poser) | CVPR 2022 | 引入物理约束优化器，大幅缓解滑步与穿模 | [Xinyu-Yi/PIP](https://github.com/Xinyu-Yi/PIP) | **推荐首选** |
| **TIP** (Transformer Inertial Poser) | SIGGRAPH Asia 2022 | Transformer 架构重建并同步估计地形 | — | 架构参考 |
| **AGRoL** | CVPR 2023 | 扩散模型做稀疏追踪重建代表作，运动平滑 | Meta 开源 | 扩散系 IMU |
| **PNP** (Physical Non-inertial Poser) | SIGGRAPH 2024 | 建模非惯性系效应，复杂动作精度更高 | [Xinyu-Yi/PNP](https://github.com/Xinyu-Yi/PNP) | **进阶首选** |
| **DiffusionPoser** | CVPR 2024 | 自回归扩散模型，支持任意数量稀疏传感器 | [diffusionposer.github.io](https://diffusionposer.github.io/) | 稀疏 IMU+扩散 |
| **DynaIP** | CVPR 2024 | 分部位建模运动动力学，缓解稀疏歧义 | [dx118/dynaip](https://github.com/dx118/dynaip) | 开源参考 |
| **GlobalPose** | SIGGRAPH 2025 | 解决长时全局位移漂移与 3D 空间接触 | [Xinyu-Yi/GlobalPose](https://github.com/Xinyu-Yi/GlobalPose) | 前沿进阶 |

---

## 二、插槽 2 & 底座：标准动作表示与文本运动生成

| 论文 | 会议 / 年份 | 核心特点 | 官方仓库 / 主页 | 选型定位 |
|---|---|---|---|---|
| **HumanML3D** | CVPR 2022 | 提出 HumanML3D 数据集及 **22 关节 263 维**标准表示 | [EricGuo5513/HumanML3D](https://github.com/EricGuo5513/HumanML3D) | **已实装于插槽 2** |
| **MDM** | ICLR 2023 | 文本引导运动扩散模型代表作（LoRA-MDM / DNO 底座） | [GuyTevet/motion-diffusion-model](https://github.com/GuyTevet/motion-diffusion-model) | 方案 B 底座 |
| **MLD** | CVPR 2023 | 潜在空间运动扩散，推理显著提速（SMooDi 底座） | [chenfengye/motion-latent-diffusion](https://github.com/chenfengye/motion-latent-diffusion) | 方案 A 底座 |
| **PriorMDM** | ICLR 2023 | 预训练 MDM 作为先验用于动作拼接与补全 | [priormdm.github.io](https://priormdm.github.io/priorMDM-page/) | 扩展参考 |
| **GMD** | ICCV 2023 | 引导式运动扩散，支持轨迹点与避障控制 | [korrawe.github.io/gmd-project](https://korrawe.github.io/gmd-project/) | 轨迹控制参考 |
| **OmniControl** | ICLR 2024 | 任意时刻控制任意关节空间位置 | [neu-vi.github.io/omnicontrol](https://neu-vi.github.io/omnicontrol/) | 关节控制参考 |
| **MoMask** | CVPR 2024 | 掩码生成范式 SOTA，支持高质量局部编辑 | [EricGuo5513/momask-codes](https://github.com/EricGuo5513/momask-codes) | 非扩散对比基线 |
| **MotionLCM** | ECCV 2024 | 潜在一致性模型，1~4 步实时可控生成 | [Dai-Wenxun/MotionLCM](https://github.com/Dai-Wenxun/MotionLCM) | 实时加速可选 |

---

## 三、插槽 3：个性化与风格化运动生成

| 论文 | 会议 / 年份 | 核心特点 | 官方仓库 / 主页 | 选型定位 |
|---|---|---|---|---|
| **Motion Puzzle** | CVPR 2022 | 部位级运动风格迁移 | [DK-Jang/motion_puzzle](https://github.com/DK-Jang/motion_puzzle) | 部位风格参考 |
| **MoST** | CVPR 2024 | 跨不同动作内容的风格迁移 Transformer | arXiv:2403.06225 | 解耦参考 |
| **MCM-LDM** | CVPR 2024 | 多条件潜在扩散风格迁移（分离轨迹/内容/风格） | CVPR 2024 | 扩散风格参考 |
| **SMooDi** | ECCV 2024 | 基于 MLD，输入「文本 + 一段参考风格动作」**免重训直接生成** | [neu-3dvi/SMooDi](https://github.com/neu-3dvi/SMooDi) | **方案 A 核心** |
| **MulSMo** | 2024 | 双向控制流多模态风格化运动生成 | arXiv:2412.09901 | 多模态风格 |
| **PersonaBooth** | CVPR 2025 | 个性化文本运动生成，并开源 **PerMo** 个性化数据集 | [airc-keti-vision/PersonaBooth](https://github.com/airc-keti-vision/PersonaBooth) | **数据集+核心参考** |
| **LoRA-MDM** | 2025 | MDM 原作者团队新作，少量动作微调轻量 LoRA 学出个人习惯 | [haimsaw/LoRA-MDM](https://github.com/haimsaw/LoRA-MDM) | **方案 B 核心** |

---

## 四、插槽 4：反事实推理与扩散运动编辑

| 论文 | 会议 / 年份 | 核心特点 | 官方仓库 / 主页 | 选型定位 |
|---|---|---|---|---|
| **Diff-SCM** | CLeaR 2022 | 扩散模型实现因果三步法（DDIM 溯因 → 干预 → 预测）奠基作 | [vios-s/Diff-SCM](https://github.com/vios-s/Diff-SCM) | 理论支撑 |
| **CausalDiffAE** | ECAI 2024 | 潜在扩散自编码器中的因果表征解耦与反事实生成 | arXiv:2404.17735 | 理论参考 |
| **DNO** | CVPR 2024 | **免训练！** 直接优化预训练 MDM 扩散噪声，实现关节受限与避障 | [korrawe/Diffusion-Noise-Optimization](https://github.com/korrawe/Diffusion-Noise-Optimization) | **方案 B 核心** |
| **MotionFix** | ECCV 2024 | 文本指令驱动 3D 动作编辑与配对数据集 | [motionfix.is.tue.mpg.de](https://motionfix.is.tue.mpg.de/) | 指令编辑参考 |
| **MotionCLR** | 2024 | **免训练！** 操控注意力实现局部动作强调、替换与风格迁移 | [IDEA-Research/MotionCLR](https://github.com/IDEA-Research/MotionCLR) | **方案 A 核心** |
| **SALAD** | CVPR 2025 | 骨骼感知潜在扩散，高质量零样本免训练文本编辑 | [seokhyeonhong/salad](https://github.com/seokhyeonhong/salad) | **最新免训练编辑** |
| **TriC-Motion** | 2026 | 引入因果与反事实解耦器的文本生成运动前沿研究 | arXiv:2602.08462 | 因果前沿参考 |
| **SuperMotion** | 2026 | 主打源动作高保真保留的文本驱动运动编辑 | arXiv:2610.01517 | 保真度参考 |

---

## 五、推荐落地拼接组合（双模式互补架构）

详见 [docs/ARCHITECTURE.md](./ARCHITECTURE.md)。系统不再要求在 A/B 之间二选一，而是以已实装的 `HumanML3D (263 维)` 桥接层为纽带，将两条路线整合为**可切换、可互补的双模式**：

- **模式 A · 零样本级联互补 (`zeroshot_cascade`)**：`PIP/PNP` + `HumanML3D Bridge` + `SMooDi`（零样本个性化事实生成 & 换人风格反事实）+ `SALAD / MotionCLR`（局部语义编辑）+ `DNO`（物理受限与避障反演编辑）——单段 6-IMU 即传即用，阶段一优先落地。
- **模式 B · 精调同底座高保真 (`lora_unified`)**：由 `SMooDi` 离线伪样本扩增破解冷启动 → `LoRA-MDM` 个人微调 + `DNO` 统一 MDM 底座溯因优化——零跨模型分布偏移，阶段二与模式 A 形成定量对比与消融实验。
