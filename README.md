# traffic-anomaly-zsvla

面向开放场景交通异常事件理解与协同处置的零样本感知与受约束 VLA 决策研究代码库。

## 技术主线

```text
视频接入与画质门控 → 零样本开放感知（闭集快检 + 几何-语义解耦）→ 抗抖动跟踪与单应性标定
→ 车道级交通参数提取 → 多模态事件理解与风险分级 → 受约束动作生成 → 独立安全校验
```

## 目录结构

```text
traffic-anomaly-zsvla/
├── src/
│   ├── perception/             # 开放感知、双速率背景差分、闭集快检、轨迹与交通参数
│   ├── event_understanding/    # 事件结构化本体、多模态时序推理与风险分级
│   ├── vla_decision/           # 受约束交通动作头与辅助信控建议生成
│   └── safety_guard/           # 动作白名单、安全规则校验、证据一致性与人工分流
├── tests/                      # 按模块镜像 src/ 的单元测试
├── data/                       # 数据说明与归一化 ROI 示例配置（不含实体视频）
├── models/                     # 模型配置与版本说明（不含权重实体）
├── deploy/                     # 部署与验证脚本
├── requirements.txt            # 基础 Python 依赖
└── pyproject.toml              # pytest 与 ruff 工具配置
```

## 环境准备

建议使用独立虚拟环境安装基础依赖：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如需在 GPU 环境下启用 D-FINE-M 闭集框差集，请额外安装 `torch` 与 `transformers`（或直接在带 GPU 的 Colab 环境中运行）。

## 测试与静态检查

```powershell
# 单元测试
.venv\Scripts\pytest.exe -v tests/

# 静态检查与格式校验
.venv\Scripts\ruff.exe check src/ tests/
.venv\Scripts\ruff.exe format --check src/ tests/
```

## 感知粗筛演示（双速率背景差分 + 可选 D-FINE-M 闭集框差集）

核心实现位于 `src/perception/dual_rate_bg.py` 与 `src/perception/dfine_detector.py`，包含：

- **双速率背景建模**：短周期快速跟踪光照变化，长周期选择性冻结前景像素防止静止抛洒物被吸收；支持多帧中值预热与边缘梯度一致性鬼影解冻。
- **双阴影与反光抑制**：结合 YCrCb 色度稳定性与缓存/前景紧致框 Sobel 梯度差分剔除阴影与浅反光。
- **闭集框空间差集（可选 GPU）**：支持接入 Apache-2.0 许可的 D-FINE-M（`ustc-community/dfine-medium-coco`），以 FP16 动态微批推理、CUDA 显存比例硬配额（`--vram-fraction`）及退出显存回收机制运行，按 `IoU >= 0.15` 或 `IoA >= 0.50` 自动剥离红灯排队静止车辆。
- **过载保护**：内置 Road ROI 多边形过滤、光照突变熔断（前景占比 > 35%）与单帧候选上限背压排序。

### 1. 纯 CPU 运行示例

```powershell
.venv\Scripts\python.exe -m src.perception.demo_dual_rate_bg `
  --video data/traffic.mp4 `
  --width 1280 --height 720 --duration-sec 60 `
  --roi-json data/traffic_road_roi_example.json
```

### 2. GPU 叠加 D-FINE-M 闭集框差集示例

```bash
python -m src.perception.demo_dual_rate_bg \
  --video outputs/traffic_60s_720p.mp4 \
  --width 1280 --height 720 --duration-sec 60 \
  --roi-json data/traffic_road_roi_example.json \
  --closed-set-model ustc-community/dfine-medium-coco \
  --batch-size 8 --vram-fraction 0.25
```

运行后在 `outputs/` 生成 2×2 四宫格对比视频、首帧归一化网格参考图、中段效果快照与逐环节耗时 JSON 报告。

## 安全与数据约定

- 不向仓库提交原始视频、图像、模型权重、内网地址或密钥文件（`.gitignore` 默认忽略 `*.mp4`、`outputs/`、`.venv/` 等）。
- 感知与决策模块不直接输出高风险控制指令，动作白名单与安全校验由独立规则模块执行。
