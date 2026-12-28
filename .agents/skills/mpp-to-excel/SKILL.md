---
name: mpp-to-excel
description: Read a Microsoft Project .mpp plan on Windows without modifying it and export a formatted multi-sheet Excel workbook (overview, WBS, stages, milestones, weekly plan, 52-week Gantt).
---

# MPP 转 Excel 实施计划工作簿

## 适用场景

- 甲方或内部只提供 Microsoft Project（`.mpp`）实施计划，需要转成可筛选、可汇报的 Excel。
- 需要保留原计划的层级（项目 → 阶段 → 周 → 任务）、工期、起止日期、资源、前置任务、备注与里程碑。
- 需要一张按计划周铺开的甘特图，用于周会或阶段评审。

## 前置条件

| 依赖 | 说明 |
|---|---|
| Windows | COM 自动化依赖 `MSProject.Application` |
| Microsoft Project 桌面版 | 能正常打开目标 `.mpp`；无需人工操作 |
| Python + `pywin32` | 仅 `dump_mpp.py` 需要，建议用已装 pywin32 的解释器 |
| Python + `openpyxl` 3.1+ | 仅 `build_workbook.py` 需要；DSH 运行时自带 |

## 安全约束

1. 源 `.mpp` 一律以只读方式打开（`FileOpenEx(..., ReadOnly=True, ...)`），结束用 `FileClose(0)`，绝不保存。
2. 不修改、不重命名、不覆盖源文件；输出写入新路径。
3. 脚本不联网、不读取项目业务数据以外的内容。

## 用法

```bash
# 1. 只读导出任务树为 JSON（绝对路径最稳妥）
python scripts/dump_mpp.py "D:/path/项目实施计划.mpp" "work/plan_dump.json"

# 2. 生成 Excel；--reference 可选，用于补充阶段目标等说明性字段
python scripts/build_workbook.py \
  --dump "work/plan_dump.json" \
  --out "out/项目实施计划.xlsx" \
  --reference "docs/project_management/99_archive/mpp-work-legacy/plan_data.json"
```

`--reference` 接受含 `stages: [{name, goal}]` 的 JSON（如本仓库的 `plan_data.json`），用于给「阶段计划」补阶段目标；缺失时该列留空，不影响其他工作表。

## 输出结构（6 个工作表）

| 工作表 | 内容 |
|---|---|
| 概览 | 项目周期、工日、任务/阶段/周/里程碑统计、资源分工、工作表索引、口径说明 |
| WBS任务清单 | 全部任务行，含层级、WBS 编号、类型、工期、起止、资源、前置任务、关键任务、备注 |
| 阶段计划 | 每个阶段的周次、起止、工日、任务数、里程碑数与阶段目标 |
| 里程碑 | 任务书里程碑的节点、所在周、日期区间、判定依据、计划日期 |
| 周计划 | W01–W52 的起止、工作日、任务数、节点、主要任务、假期折减说明 |
| 甘特图 | 52 周时间轴，按阶段着色的任务条、阶段汇总条与里程碑菱形 |

## 口径约定

- 层级：`OutlineLevel` 1=项目、2=阶段、3=周、4=任务；脚本按此推导归属。
- 工期：MS Project 的 `Duration` 为分钟，按 480 分钟/工日折算。
- 里程碑：`Milestone=True` 的任务；任务书里程碑另按备注中的「任务书里程碑：」识别。
- 周次：取第 3 层任务名（`W01`…`W52`）；甘特图横轴按周顺序排布，不按日期反推，以兼容 0 工期的假期周。
- 日期：Excel 中写为日期类型，显示 `yyyy-mm-dd`；时间部分（08:00/17:00）不展示。

## 验证清单

1. `dump_mpp.py` 输出的 `task_count` 与 Project 中任务数一致。
2. 重开工作簿，核对：工作表名、WBS 行数、阶段数、周数、里程碑数、首末任务日期。
3. 抽查 2–3 个任务的工期与起止日期是否与 `.mpp` 一致。
4. 甘特图抽查：首个任务条落在正确周列，里程碑落在其完成周。
5. 渲染预览检查表头、换行、列宽与颜色，确认无溢出。

## 已知限制

- 仅支持 Windows + 已安装 Microsoft Project；无 Project 时改用 `mpxj`（Java）或 `MPXJ` Python 绑定。
- 不导出基线、成本、自定义域、资源日历细节；需要时扩展 `dump_mpp.py` 的字段列表。
- 甘特图为静态色块，不含依赖箭头；依赖关系保留在「WBS任务清单」的前置任务列。
