# KineCF 团队协作与开发规范

本文档约定 `KineCF` 仓库的分支协作流程、真实算法模块接入标准、数据与权重存放规范，确保团队成员并行开发不冲突、不破坏演示主干。

---

## 一、Git 分支与提交规范

### 1. 分支命名
- `main`：稳定可演示主干，**随时保证 `python app.py` 可直接运行且全部单元测试通过**。
- 功能分支从 `main` 切出，命名格式：
  - `feat/imu-pip`（接入插槽 1：PIP/PNP 模型）
  - `feat/personalize-smoodi`（接入插槽 3：SMooDi 或 LoRA-MDM）
  - `feat/cf-dno`（接入插槽 4：DNO / MotionCLR / SALAD）
  - `feat/ui-threejs`（前端 3D 渲染或交互增强）
  - `fix/<简短描述>`（缺陷修复）
  - `docs/<简短描述>`（文档与文献更新）

### 2. Commit Message 约定
使用简洁的 `<type>(<scope>): <说明>` 格式，例如：
- `feat(imu): add PIP sparse 6-IMU reconstructor adapter`
- `feat(cf): integrate DNO noise optimization for joint constraints`
- `fix(format): handle 24-joint SMPL npz input without fps field`
- `docs(readme): add CUDA environment setup notes`

### 3. 合并前自检清单（PR Checklist）
向 `main` 提 Pull Request 前，请确保本地执行以下两项通过：
1. 单元测试全部通过：
   ```bash
   python -m unittest discover -s tests -v
   ```
2. 默认 Mock 模式依然可零 GPU 启动（不能因为新增 `import torch` 导致没装 CUDA 的队友启动 `python app.py` 报错）：
   - **硬性约定**：所有依赖 `torch` / `smplx` 等重型库的 `import` 必须写在对应真实适配器内部或 `_load_model()` 中做**延迟导入（lazy import）**，切勿在 `backend/registry.py` 顶层强行导入。

---

## 二、如何接入真实算法模型（标准 4 步）

`KineCF` 将系统拆分为 4 个互不干扰的模块，每位成员只需认领对应插槽：

1. **复制模板**：从 `backend/adapters/templates/` 复制你负责模块的模板到 `backend/adapters/`：
   - 插槽 1（IMU 重建）：`pip_imu_template.py` → `backend/adapters/pip_imu.py`
   - 插槽 3（模式 A · 零样本个性化）：`smoodi_personalize_template.py` → `backend/adapters/smoodi_personalize.py`
   - 插槽 3（模式 B · 轻量 LoRA 个性化）：`lora_mdm_personalize_template.py` → `backend/adapters/lora_mdm_personalize.py`
   - 插槽 4（反事实推理）：`dno_counterfactual_template.py` → `backend/adapters/dno_counterfactual.py`
2. **遵守统一数据契约**：
   - 坐标系：**右手系、Y 轴朝上、单位米、地面为 `y = 0`**；
   - 关节顺序：标准 SMPL / HumanML3D 前 **22 个核心关节**（见 `backend/schemas.py` 中的 `JOINT_NAMES`）；
   - 特征格式：HumanML3D 标准 `(T, 263)`，可直接调用 `backend/adapters/humanml3d_format.py` 里的 `joints_to_humanml3d_263` 与 `recover_from_ric_263`；
   - 类属性中将 `mode = "real"` 标注清楚。
3. **注册适配器**：在 `backend/registry.py` 中使用延迟工厂函数或安全导入注册你的类，并保留 `"mock"` 作为默认兜底选项。
4. **补充单元测试**：在 `tests/` 下为你新增的适配器补充最小冒烟测试（可在无 GPU 时使用 `@unittest.skipUnless` 跳过重型权重推理）。

---

## 三、大文件、权重与隐私红线

为保持公共仓库清爽、避免超过 GitHub 单文件 100MB 限制及版权/隐私风险，**严禁将以下文件提交进 Git**（均已在 `.gitignore` 中配置）：

- 任何模型权重文件（`*.pt`、`*.pth`、`*.ckpt`、`*.safetensors`、`*.onnx`、`*.pkl`），请统一放在本地 `weights/<模型名>/`，并在文档中写明下载链接。
- 外部完整开源数据集（`HumanML3D`、`PerMo`、`DIP-IMU`、`AMASS`、`SMPL`），统一放本地 `data/<数据集名>/`。
- 第三方论文完整源码目录，统一放本地 `third_party/<仓库名>/`（建议用 Git submodule 或在文档中给 clone 命令）。
- 个人聊天截图、未脱敏受试者隐私信息与大体积第三方论文 PDF（本地放在 `资料/`，公共文献列表维护在 `docs/PAPERS.md`）。

---

## 四、代码风格建议

- Python 面向 **3.10+**，函数签名尽量补全类型标注（Type Hints）。
- 行宽不超过 110 字符（配置见 `pyproject.toml`）。
- 前端页面保持零外部 CDN 依赖（如后续引入 Three.js，建议采用本地 vendor 文件以便离线答辩）。
