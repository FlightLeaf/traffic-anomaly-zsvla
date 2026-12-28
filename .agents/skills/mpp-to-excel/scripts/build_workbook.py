# -*- coding: utf-8 -*-
"""从 dump_mpp.py 的任务树 JSON 生成六工作表实施计划工作簿。

用法:
    python build_workbook.py --dump plan_dump.json --out plan.xlsx [--reference plan_data.json]

工作表：概览 / WBS任务清单 / 阶段计划 / 里程碑 / 周计划 / 甘特图
"""
import argparse
import json
import math
import os
import re
import sys
from datetime import date, datetime, timedelta

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.properties import PageSetupProperties

FONT = "微软雅黑"
MIN_PER_DAY = 480
NAVY = "1F3864"
BLUE = "2F5597"
PALE = "D9E2F3"
GREY = "F2F2F2"
THIN_GREY = "D9D9D9"

STAGE_STYLES = [
    {"dark": "1F4E79", "light": "DEEBF7", "mid": "5B9BD5"},
    {"dark": "2E75B6", "light": "DDEBF7", "mid": "9DC3E6"},
    {"dark": "548235", "light": "E2EFDA", "mid": "A9D08E"},
    {"dark": "BF8F00", "light": "FFF2CC", "mid": "FFD966"},
    {"dark": "C00000", "light": "FCE4D6", "mid": "F4B183"},
]

THIN = Side(style="thin", color=THIN_GREY)
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
WHITE_SIDE = Side(style="thin", color="FFFFFF")
HDR_BORDER = Border(left=WHITE_SIDE, right=WHITE_SIDE, top=WHITE_SIDE, bottom=WHITE_SIDE)


def font(size=10, bold=False, color="000000", italic=False):
    return Font(name=FONT, size=size, bold=bold, color=color, italic=italic)


def fill(color):
    return PatternFill(fill_type="solid", fgColor=color)


def align(horizontal="left", vertical="center", wrap=True, indent=0):
    return Alignment(horizontal=horizontal, vertical=vertical,
                     wrap_text=wrap, indent=indent)


def put(ws, row, col, value=None, ft=None, bg=None, al=None, border=True, fmt=None):
    cell = ws.cell(row=row, column=col)
    if value is not None:
        cell.value = value
    if ft is not None:
        cell.font = ft
    if bg is not None:
        cell.fill = bg if isinstance(bg, PatternFill) else fill(bg)
    if al is not None:
        cell.alignment = al
    if border:
        cell.border = BORDER
    if fmt is not None:
        cell.number_format = fmt
    return cell


def block(ws, r1, c1, r2, c2, value=None, ft=None, bg=None, al=None,
          border=True, fmt=None):
    for r in range(r1, r2 + 1):
        for c in range(c1, c2 + 1):
            put(ws, r, c, value if (r == r1 and c == c1) else None,
                ft, bg, al, border, fmt)
    if (r1, c1) != (r2, c2):
        ws.merge_cells(start_row=r1, start_column=c1, end_row=r2, end_column=c2)


def text_units(text):
    if text is None:
        return 0
    return sum(2 if ord(ch) > 127 else 1 for ch in str(text))


def lines_for(text, units):
    return max(1, math.ceil(text_units(text) / max(units, 1)))


def note_lines(text, units):
    if not text:
        return 1
    return sum(lines_for(part, units) for part in str(text).split("\n"))


def shorten(text, units):
    if text_units(text) <= units:
        return text
    out = []
    total = 0
    for char in text:
        width = 2 if ord(char) > 127 else 1
        if total + width > units - 2:
            break
        out.append(char)
        total += width
    return "".join(out) + "…"


def clean_note(text):
    if not text:
        return ""
    return re.sub(r"\r\n?|\n", "\n", str(text)).strip()


def as_datetime(value):
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d %H:%M")


def as_date(value):
    dt = as_datetime(value)
    return dt.date() if dt else None


def parse_fields(note):
    fields = {}
    for line in re.split(r"[\r\n]+", note or ""):
        line = line.strip()
        if "：" in line:
            key, val = line.split("：", 1)
            fields[key.strip()] = val.strip()
    return fields


class Plan:
    def __init__(self, dump, reference=None):
        self.dump = dump
        self.tasks = sorted(
            [t for t in dump.get("tasks", []) if t.get("ID") is not None],
            key=lambda t: t["ID"],
        )
        if not self.tasks:
            raise SystemExit("任务列表为空，检查 dump 文件。")

        self.project = self.tasks[0]
        self.stages = []
        self.weeks = []
        self.leaves = []
        self.stage_of = {}
        current_stage = None
        current_week = None

        for task in self.tasks:
            level = task.get("OutlineLevel")
            if level == 1:
                self.project = task
            elif level == 2:
                current_stage = {
                    "task": task, "weeks": [], "index": len(self.stages),
                }
                self.stages.append(current_stage)
                current_week = None
            elif level == 3:
                if current_stage is None:
                    raise SystemExit("第 %s 行缺少阶段父任务。" % task.get("ID"))
                current_week = {
                    "task": task, "leaves": [], "index": len(self.weeks),
                    "stage": current_stage,
                }
                self.weeks.append(current_week)
                current_stage["weeks"].append(current_week)
            elif level == 4:
                if current_week is None:
                    raise SystemExit("第 %s 行缺少周父任务。" % task.get("ID"))
                current_week["leaves"].append(task)
                self.leaves.append(task)
                self.stage_of[task["ID"]] = current_stage["index"]

        for stage in self.stages:
            self.stage_of[stage["task"]["ID"]] = stage["index"]
            for week in stage["weeks"]:
                self.stage_of[week["task"]["ID"]] = stage["index"]

        self.start = as_date(self.project.get("Start"))
        self.finish = as_date(self.project.get("Finish"))
        self.workdays = self.days(self.project)
        self.calendar_days = (self.finish - self.start).days + 1

        self.milestones = [t for t in self.tasks if t.get("Milestone")]
        self.milestone_leaves = [t for t in self.leaves if t.get("Milestone")]
        self.taskbook_ms = [
            t for t in self.milestones
            if "任务书里程碑" in (t.get("Notes") or "")
        ]
        self.holiday_ms = [
            t for t in self.milestones if t not in self.taskbook_ms
        ]
        self.work_tasks = [t for t in self.leaves if not t.get("Milestone")]
        self.week_of = {}
        for stage in self.stages:
            for week in stage["weeks"]:
                for leaf in week["leaves"]:
                    self.week_of[leaf["ID"]] = week["task"].get("Name", "")

        self.goals = {}
        for stage in (reference or {}).get("stages", []):
            self.goals[stage.get("name", "")] = stage.get("goal", "")

    @staticmethod
    def days(task):
        return int(round((task.get("Duration") or 0) / MIN_PER_DAY))

    @staticmethod
    def short_stage(name):
        return (name or "").split("：")[0]

    def stage_name(self, index):
        return self.short_stage(self.stages[index]["task"].get("Name"))

    def goal_for(self, stage):
        return self.goals.get(self.short_stage(stage["task"].get("Name")), "")

    def week_label(self, week):
        return week["task"].get("Name", "")

    def grid_start(self, week_index):
        return self.start + timedelta(days=7 * week_index)

    def grid_end(self, week_index):
        if week_index == len(self.weeks) - 1:
            return self.finish
        return self.grid_start(week_index) + timedelta(days=6)

    def resource_stats(self):
        stats = {}
        for task in self.leaves:
            raw = (task.get("ResourceNames") or "").strip()
            names = [x.strip() for x in re.split(r"[,，;；]", raw) if x.strip()]
            if not names:
                names = ["未分配"]
            index = self.stage_of.get(task["ID"])
            stage_name = self.stage_name(index) if index is not None else "—"
            for name in names:
                item = stats.setdefault(name, {"count": 0, "stages": set()})
                item["count"] += 1
                item["stages"].add(stage_name)
        order = [r.get("Name") for r in self.dump.get("resources", [])]
        order.append("未分配")
        stage_order = {
            self.short_stage(stage["task"].get("Name")): stage["index"]
            for stage in self.stages
        }
        rows = []
        for name in order:
            if name in stats:
                stage_text = "、".join(
                    sorted(stats[name]["stages"],
                           key=lambda x: stage_order.get(x, 99)))
                rows.append((name, stats[name]["count"], stage_text))
        for name, item in stats.items():
            if name not in order:
                stage_text = "、".join(
                    sorted(item["stages"], key=lambda x: stage_order.get(x, 99)))
                rows.append((name, item["count"], stage_text))
        return rows


# ---------------------------------------------------------------------------
# 通用样式
# ---------------------------------------------------------------------------

def set_sheet(ws, tab_color, landscape=True, paper=8, zoom=90,
              gridlines=True, title_rows=None):
    ws.sheet_properties.tabColor = tab_color
    ws.sheet_view.showGridLines = gridlines
    ws.sheet_view.zoomScale = zoom
    if landscape:
        ws.page_setup.orientation = "landscape"
        ws.page_setup.paperSize = paper
    ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_options.horizontalCentered = True
    if title_rows:
        ws.print_title_rows = title_rows


def section(ws, row, text, ncols=6):
    block(ws, row, 1, row, ncols, text, font(11, True, "FFFFFF"),
          fill(NAVY), align("left", "center", False))
    ws.row_dimensions[row].height = 22


def kv(ws, row, label, value, ncols=6, height=20, fmt=None):
    block(ws, row, 1, row, 1, label, font(10, True, "1F1F1F"),
          fill(GREY), align("left", "center", False))
    block(ws, row, 2, row, ncols, value, font(10), None,
          align("left", "center"), fmt=fmt)
    ws.row_dimensions[row].height = height


def table_header(ws, row, headers, spans=None, height=30):
    """headers: 文本列表；spans: [(起始列, 结束列), ...]"""
    if spans is None:
        spans = [(i + 1, i + 1) for i in range(len(headers))]
    for text, (c1, c2) in zip(headers, spans):
        block(ws, row, c1, row, c2, text, font(9.5, True, "FFFFFF"),
              fill(BLUE), align("center", "center"))
    ws.row_dimensions[row].height = height


# ---------------------------------------------------------------------------
# 1. 概览
# ---------------------------------------------------------------------------

def build_overview(wb, plan):
    ws = wb.active
    ws.title = "概览"
    set_sheet(ws, NAVY, gridlines=False)

    widths = {"A": 16, "B": 26, "C": 20, "D": 18, "E": 20, "F": 46}
    for col, width in widths.items():
        ws.column_dimensions[col].width = width

    block(ws, 1, 1, 1, 6, "项目实施计划", font(20, True, "FFFFFF"),
          fill(NAVY), align("left", "center", False))
    ws.row_dimensions[1].height = 40

    block(ws, 2, 1, 2, 6, plan.project.get("Name", ""), font(11, True, "1F1F1F"),
          fill(PALE), align("left", "center"))
    ws.row_dimensions[2].height = 34

    source = os.path.basename(plan.dump.get("file", ""))
    block(ws, 3, 1, 3, 6,
          "由 Microsoft Project 文件《%s》只读导出 · 生成日期 %s" % (
              source, date.today().isoformat()),
          font(9, False, "595959"), None, align("left", "center", False))
    ws.row_dimensions[3].height = 18

    row = 5
    section(ws, row, "一、项目基本信息")
    row += 1

    milestones_note = "MS Project 标记 %d 个 0 工期节点，其中任务书里程碑 %d 个、假期节点 %d 个" % (
        len(plan.milestones), len(plan.taskbook_ms), len(plan.holiday_ms))
    resource_names = "、".join(r.get("Name", "") for r in plan.dump.get("resources", []))
    info = [
        ("项目名称", plan.project.get("Name", "")),
        ("计划周期", "%s — %s" % (plan.start.isoformat(), plan.finish.isoformat())),
        ("日历跨度", "%d 天（含节假日）" % plan.calendar_days),
        ("计划工日", "%d 个工日（按 480 分钟/工日折算）" % plan.workdays),
        ("任务规模", "%d 行：阶段 %d 个、周节点 %d 个、任务 %d 项、里程碑 %d 个（含 W09 假期周节点）" % (
            len(plan.tasks), len(plan.stages), len(plan.weeks),
            len(plan.work_tasks), len(plan.milestones))),
        ("里程碑", milestones_note),
        ("资源分工", "%d 类：%s" % (len(plan.dump.get("resources", [])), resource_names)),
        ("关键路径", "测试集冻结 → 感知轨迹输出 → 事件理解稳定 → 安全校验上线 → "
                     "辅助信控联调 → 现场测试与指标复测"),
        ("数据口径", "任务、日期、工期、资源与备注取自《%s》；阶段目标引自 "
                     "implementation-plan 报告，仅作说明。" % source),
    ]
    for label, value in info:
        kv(ws, row, label, value, height=32 if text_units(value) > 90 else 22)
        row += 1

    row += 1
    section(ws, row, "二、资源分工")
    row += 1
    table_header(ws, row, ["资源", "承担任务数", "涉及阶段"],
                 spans=[(1, 1), (2, 2), (3, 6)], height=24)
    row += 1
    for name, count, stages in plan.resource_stats():
        block(ws, row, 1, row, 1, name, font(10, name != "未分配"),
              None, align("left"))
        block(ws, row, 2, row, 2, count, font(10), None, align("center"))
        block(ws, row, 3, row, 6, stages or "—", font(9.5), None, align("left"))
        ws.row_dimensions[row].height = 20
        row += 1

    row += 1
    section(ws, row, "三、工作表索引")
    row += 1
    table_header(ws, row, ["工作表", "内容说明", "建议用途"],
                 spans=[(1, 1), (2, 4), (5, 6)], height=24)
    row += 1
    index = [
        ("WBS任务清单", "全部 %d 行任务：层级、WBS 编号、工期、起止、资源、前置任务、备注" % len(plan.tasks),
         "筛选、核对与变更比对"),
        ("阶段计划", "%d 个阶段的周次、起止、工日、任务数、里程碑与阶段目标" % len(plan.stages),
         "阶段评审与资源盘点"),
        ("里程碑", "%d 个任务书里程碑的节点、日期区间与判定依据" % len(plan.taskbook_ms),
         "验收对标与节点提醒"),
        ("周计划", "%d 个计划周的日期、工作日、任务、节点与假期说明" % len(plan.weeks),
         "周会跟踪与偏差分析"),
        ("甘特图", "52 周时间轴：按阶段着色的任务条、阶段汇总条与里程碑菱形",
         "进度汇报与排期沟通"),
    ]
    for name, desc, usage in index:
        block(ws, row, 1, row, 1, name, font(10, True), None, align("left"))
        block(ws, row, 2, row, 4, desc, font(9.5), None, align("left"))
        block(ws, row, 5, row, 6, usage, font(9.5), None, align("left"))
        ws.row_dimensions[row].height = 30
        row += 1

    row += 1
    section(ws, row, "四、口径说明")
    row += 1
    notes = [
        "1. 源文件以只读方式打开，未修改 .mpp；本工作簿为静态快照，计划变更后请重新生成。",
        "2. 任务层级：1 项目 / 2 阶段 / 3 周 / 4 任务；WBS 编号沿用 Project 的 OutlineNumber。",
        "3. 里程碑：Project 标记 8 个 0 工期节点，其中任务书里程碑 6 个，W09 春节假期节点 2 个"
        "（周汇总与明细任务各 1 个）；后者在「周计划」中体现，不计入任务书里程碑。",
        "4. 工期按 480 分钟/工日折算；W09 为春节整周假期，0 工日，不占日历工期。",
        "5. 周次为计划周 W01–W52；W52 延至 2027-12-14，共 7 个工日。",
        "6. 甘特图按周顺序铺排，色块按阶段区分；依赖关系见「WBS任务清单」的前置任务列。",
    ]
    for text in notes:
        block(ws, row, 1, row, 6, text, font(9.5, False, "404040"), None,
              align("left", "center"))
        ws.row_dimensions[row].height = 30 if text_units(text) > 110 else 20
        row += 1

    ws.print_area = "A1:F%d" % (row - 1)
    ws.page_setup.orientation = "portrait"


# ---------------------------------------------------------------------------
# 2. WBS 任务清单
# ---------------------------------------------------------------------------

def build_wbs(wb, plan):
    ws = wb.create_sheet("WBS任务清单")
    set_sheet(ws, BLUE, title_rows="1:1")
    headers = ["序号", "ID", "层级", "WBS", "任务名称", "阶段", "周次", "类型",
               "工期(天)", "开始", "完成", "资源", "前置任务", "关键",
               "总时差", "备注"]
    widths = [6, 6, 6, 10, 58, 10, 8, 9, 10, 12, 12, 12, 10, 7, 8, 46]
    for idx, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = width

    for col, text in enumerate(headers, start=1):
        put(ws, 1, col, text, font(9.5, True, "FFFFFF"), BLUE,
            align("center", "center"))
    ws.row_dimensions[1].height = 40

    for offset, task in enumerate(plan.tasks):
        row = offset + 2
        level = task.get("OutlineLevel") or 1
        index = plan.stage_of.get(task["ID"])
        stage_label = "—" if level == 1 else (
            plan.stage_name(index) if index is not None else "—")
        if level == 3:
            week_label = task.get("Name", "")
        elif level == 4:
            week_label = plan.week_of.get(task["ID"], "—")
        else:
            week_label = "—"

        if level == 4 and task.get("Milestone"):
            type_label = "里程碑"
            name = "◆ " + (task.get("Name") or "")
        else:
            type_label = {1: "项目", 2: "阶段", 3: "周"}.get(level, "任务")
            if level == 3 and task.get("Milestone"):
                type_label = "周（假期）"
            name = task.get("Name") or ""

        duration = Plan.days(task)
        start = as_date(task.get("Start"))
        finish = as_date(task.get("Finish"))
        resource = (task.get("ResourceNames") or "") if level == 4 else ""
        predecessors = task.get("Predecessors") or ""
        critical = "是" if task.get("Critical") else ""
        slack = task.get("TotalSlack")
        slack = "" if slack is None else int(round(slack / MIN_PER_DAY))
        note = clean_note(task.get("Notes"))
        if level == 3 and duration == 0:
            week_index = next((w["index"] for w in plan.weeks
                               if w["task"]["ID"] == task["ID"]), None)
            if week_index is not None:
                start = plan.grid_start(week_index)
                finish = plan.grid_end(week_index)
            if not note:
                child = next((leaf for w in plan.weeks
                              if w["task"]["ID"] == task["ID"]
                              for leaf in w["leaves"]), None)
                note = clean_note(child.get("Notes")) if child else ""
        if "任务书里程碑" in note:
            fields = parse_fields(note)
            note = "判定依据：%s（详见「里程碑」）" % fields.get("判定依据", "")

        if level == 1:
            bg, ft = NAVY, font(10, True, "FFFFFF")
        elif level == 2:
            style = STAGE_STYLES[index % len(STAGE_STYLES)]
            bg, ft = style["light"], font(10, True, style["dark"])
        elif level == 3:
            bg, ft = GREY, font(9.5, False, "404040")
        elif task.get("Milestone"):
            bg, ft = "FFF2CC", font(9.5, True, "7F6000")
        else:
            bg, ft = None, font(9.5)

        indent = 0 if level <= 2 else (level - 1) * 2
        values = [
            offset + 1, task.get("ID"), level, task.get("OutlineNumber"),
            name, stage_label, week_label, type_label, duration, start, finish,
            resource, predecessors, critical, slack, note,
        ]
        for col, value in enumerate(values, start=1):
            center = col in (1, 2, 3, 4, 8, 9, 14, 15)
            if col == 5:
                alignment = align("left", "center", True, indent)
            elif col == 16:
                alignment = align("left", "top", True)
            elif col in (6, 7, 12, 13):
                alignment = align("left", "center", True)
            else:
                alignment = align("center", "center", True)
            fmt = "yyyy-mm-dd" if col in (10, 11) else None
            put(ws, row, col, value, ft, bg, alignment, fmt=fmt)

        name_lines = lines_for(name, 58)
        note_line_count = note_lines(note, 46)
        ws.row_dimensions[row].height = max(18, min(90, 15 * max(name_lines, note_line_count) + 4))

    last = len(plan.tasks) + 1
    ws.auto_filter.ref = "A1:P%d" % last
    ws.freeze_panes = "C2"
    ws.print_area = "A1:P%d" % last


# ---------------------------------------------------------------------------
# 3. 阶段计划
# ---------------------------------------------------------------------------

def build_stages(wb, plan):
    ws = wb.create_sheet("阶段计划")
    set_sheet(ws, "548235")
    headers = ["序号", "阶段", "周次范围", "开始", "完成", "日历天数",
               "计划工日", "任务数", "里程碑", "阶段目标"]
    widths = [6, 30, 14, 12, 12, 10, 10, 9, 9, 78]
    for idx, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = width
    for col, text in enumerate(headers, start=1):
        put(ws, 1, col, text, font(9.5, True, "FFFFFF"), BLUE,
            align("center", "center"))
    ws.row_dimensions[1].height = 30

    total_work = total_tasks = total_ms = 0
    for offset, stage in enumerate(plan.stages):
        row = offset + 2
        task = stage["task"]
        index = stage["index"]
        start = as_date(task.get("Start"))
        finish = as_date(task.get("Finish"))
        workdays = Plan.days(task)
        weeks = stage["weeks"]
        week_range = "%s–%s" % (plan.week_label(weeks[0]), plan.week_label(weeks[-1]))
        task_count = sum(1 for w in weeks for t in w["leaves"] if not t.get("Milestone"))
        ms_count = sum(1 for w in weeks for t in w["leaves"]
                       if t.get("Milestone") and "任务书里程碑" in (t.get("Notes") or ""))
        goal = plan.goal_for(stage) or "—"
        style = STAGE_STYLES[index % len(STAGE_STYLES)]
        values = [offset + 1, plan.short_stage(task.get("Name")), week_range,
                  start, finish, (finish - start).days + 1, workdays,
                  task_count, ms_count, goal]
        for col, value in enumerate(values, start=1):
            center = col not in (2, 10)
            put(ws, row, col, value, font(9.5, col == 2, style["dark"] if col == 2 else "000000"),
                style["light"] if col == 2 else None,
                align("center" if center else "left", "center"), fmt="yyyy-mm-dd" if col in (4, 5) else None)
        ws.row_dimensions[row].height = max(34, 16 * lines_for(goal, 74))
        total_work += workdays
        total_tasks += task_count
        total_ms += ms_count

    row = len(plan.stages) + 2
    total_values = ["合计", "", "", plan.start, plan.finish, plan.calendar_days,
                    total_work, total_tasks, total_ms, ""]
    for col, value in enumerate(total_values, start=1):
        put(ws, row, col, value, font(9.5, True), PALE,
            align("center" if col not in (2, 10) else "left", "center"),
            fmt="yyyy-mm-dd" if col in (4, 5) else None)
    ws.row_dimensions[row].height = 22

    note = ("说明：阶段起止日期、计划工日取自 .mpp 汇总任务；任务数与里程碑数按第 4 层任务统计，"
            "里程碑仅计任务书里程碑；阶段目标引自 docs/project_management/01_baseline/implementation-plan/latex/main.tex 表 1-1。")
    row += 2
    block(ws, row, 1, row, 10, note, font(9, False, "595959"), None,
          align("left", "center", False))
    ws.row_dimensions[row].height = 30
    ws.freeze_panes = "A2"


# ---------------------------------------------------------------------------
# 4. 里程碑
# ---------------------------------------------------------------------------

def build_milestones(wb, plan):
    ws = wb.create_sheet("里程碑")
    set_sheet(ws, "BF8F00")
    headers = ["序号", "里程碑", "任务书计划节点", "所在周", "日期区间",
               "判定依据", "计划日期", "完成周次", "距结束(天)"]
    widths = [6, 34, 16, 12, 24, 58, 12, 10, 12]
    for idx, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = width
    for col, text in enumerate(headers, start=1):
        put(ws, 1, col, text, font(9.5, True, "FFFFFF"), BLUE,
            align("center", "center"))
    ws.row_dimensions[1].height = 30

    for offset, task in enumerate(plan.taskbook_ms):
        row = offset + 2
        fields = parse_fields(task.get("Notes"))
        name = fields.get("任务书里程碑") or task.get("Name", "")
        node = fields.get("计划节点", "—")
        weeks = fields.get("所在周", "—")
        date_range = fields.get("日期", "—")
        criteria = fields.get("判定依据", "—")
        plan_date = as_date(task.get("Finish"))
        week = next((w for st in plan.stages for w in st["weeks"]
                     if task in w["leaves"]), None)
        week_label = plan.week_label(week) if week else "—"
        values = [offset + 1, "◆ " + name, node, weeks, date_range, criteria,
                  plan_date, week_label, (plan.finish - plan_date).days]
        for col, value in enumerate(values, start=1):
            put(ws, row, col, value, font(9.5, col == 2, "7F6000" if col == 2 else "000000"),
                "FFF2CC" if col == 2 else None,
                align("center" if col not in (2, 3, 6) else "left", "center"),
                fmt="yyyy-mm-dd" if col == 7 else None)
        ws.row_dimensions[row].height = max(32, 15 * lines_for(criteria, 56) + 8)

    row = len(plan.taskbook_ms) + 3
    block(ws, row, 1, row, 9, "其他 0 工期节点（MS Project 标记为里程碑）",
          font(10, True, "FFFFFF"), BLUE, align("left", "center", False))
    ws.row_dimensions[row].height = 22
    row += 1
    table_header(ws, row, ["节点", "所在周", "日期", "说明"],
                 spans=[(1, 2), (3, 3), (4, 5), (6, 9)], height=22)
    row += 1

    holiday_rows = []
    week_nine = next((w for w in plan.weeks if plan.week_label(w) == "W09"), None)
    if week_nine:
        holiday_rows.append((
            "W09 春节假期（周汇总）", "W09", "2027-02-05—02-12",
            "整周假期，任务量下调；该周不占日历工期，仅后台训练与自主文档整理。",
        ))
        detail = next((t for t in week_nine["leaves"] if t.get("Milestone")), None)
        if detail:
            holiday_rows.append((
                "春节假期整周（明细任务）", "W09", "2027-02-05—02-12",
                clean_note(detail.get("Notes")).replace("\n", " "),
            ))
    for item in holiday_rows:
        block(ws, row, 1, row, 2, item[0], font(9.5), None, align("left"))
        block(ws, row, 3, row, 3, item[1], font(9.5), None, align("center"))
        block(ws, row, 4, row, 5, item[2], font(9.5), None, align("center"))
        block(ws, row, 6, row, 9, item[3], font(9), None, align("left"))
        ws.row_dimensions[row].height = 42
        row += 1

    row += 1
    note = ("说明：MS Project 将 8 个 0 工期节点标记为里程碑，其中任务书里程碑 6 个、"
            "W09 春节假期节点 2 个（周汇总与明细任务各 1 个）。后者为假期降载标记，"
            "不计入任务书里程碑；任务书里程碑的判定依据取自 .mpp 备注。")
    block(ws, row, 1, row, 9, note, font(9, False, "595959"), None,
          align("left", "center", False))
    ws.row_dimensions[row].height = 40
    ws.freeze_panes = "C2"


# ---------------------------------------------------------------------------
# 5. 周计划
# ---------------------------------------------------------------------------

def build_weeks(wb, plan):
    ws = wb.create_sheet("周计划")
    set_sheet(ws, "7030A0")
    headers = ["周次", "阶段", "月份", "开始", "结束", "工作日", "任务数",
               "节点", "主要任务", "说明"]
    widths = [8, 26, 9, 12, 12, 8, 8, 34, 82, 48]
    for idx, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = width
    for col, text in enumerate(headers, start=1):
        put(ws, 1, col, text, font(9.5, True, "FFFFFF"), BLUE,
            align("center", "center"))
    ws.row_dimensions[1].height = 30

    total_work = total_tasks = total_nodes = 0
    for offset, week in enumerate(plan.weeks):
        row = offset + 2
        task = week["task"]
        stage = week["stage"]
        start = plan.grid_start(week["index"])
        finish = plan.grid_end(week["index"])
        workdays = Plan.days(task)
        leaves = week["leaves"]
        tasks = [t for t in leaves if not t.get("Milestone")]
        nodes = [t for t in leaves if t.get("Milestone")]
        node_text = "；".join(t.get("Name", "") for t in nodes)
        task_text = "；".join(t.get("Name", "") for t in tasks)
        note = clean_note(task.get("Notes"))
        if not note and nodes:
            note = clean_note(nodes[0].get("Notes"))
        if "任务书里程碑" in note:
            note = "任务书里程碑节点；日期区间与判定依据见「里程碑」工作表。"
        note = note.replace("\n", "；")

        bg = None
        if workdays == 0:
            bg = "D9D9D9"
        elif workdays != 5:
            bg = "FFF2CC"

        values = [plan.week_label(week), plan.short_stage(stage["task"].get("Name")),
                  start.strftime("%Y-%m"), start, finish, workdays, len(tasks),
                  node_text, task_text, note]
        for col, value in enumerate(values, start=1):
            center = col in (1, 3, 4, 5, 6, 7)
            put(ws, row, col, value, font(9.5, col == 1),
                bg,
                align("center" if center else "left", "center"),
                fmt="yyyy-mm-dd" if col in (4, 5) else None)
        lines = max(lines_for(task_text, 78), note_lines(note, 44), 1)
        ws.row_dimensions[row].height = max(20, min(90, 15 * lines + 3))
        total_work += workdays
        total_tasks += len(tasks)
        total_nodes += len(nodes)

    row = len(plan.weeks) + 2
    total_values = ["合计", "", "", plan.start, plan.finish, total_work,
                    total_tasks, total_nodes, "", ""]
    for col, value in enumerate(total_values, start=1):
        put(ws, row, col, value, font(9.5, True), PALE,
            align("center" if col not in (2, 9, 10) else "left", "center"),
            fmt="yyyy-mm-dd" if col in (4, 5) else None)
    ws.row_dimensions[row].height = 22

    note = ("说明：工作日与任务数取自 .mpp 周汇总任务；黄色底纹为假期折减周，灰色为整周假期；"
            "「节点」为任务书中该周应达成的里程碑，「说明」保留 .mpp 中的假期与降载备注。")
    row += 2
    block(ws, row, 1, row, 10, note, font(9, False, "595959"), None,
          align("left", "center", False))
    ws.row_dimensions[row].height = 30
    ws.auto_filter.ref = "A1:J%d" % (len(plan.weeks) + 1)
    ws.freeze_panes = "C2"


# ---------------------------------------------------------------------------
# 6. 甘特图
# ---------------------------------------------------------------------------

def build_gantt(wb, plan):
    ws = wb.create_sheet("甘特图")
    set_sheet(ws, "C00000", zoom=80, title_rows="2:5")

    left_widths = [6, 60, 10, 10.5, 11, 11, 7]
    for idx, width in enumerate(left_widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = width
    week_cols = len(plan.weeks)
    for idx in range(week_cols):
        ws.column_dimensions[get_column_letter(8 + idx)].width = 4.6

    last_col = 7 + week_cols
    block(ws, 1, 1, 1, last_col,
          "项目实施计划甘特图（2026-12-14 — 2027-12-14，共 %d 个计划周）" % week_cols,
          font(16, True, "FFFFFF"), NAVY, align("left", "center", False))
    ws.row_dimensions[1].height = 32

    block(ws, 2, 1, 2, 7, "月份", font(9, True, "FFFFFF"), BLUE,
          align("center", "center"))
    months = []
    for idx, week in enumerate(plan.weeks):
        label = plan.grid_start(idx).strftime("%Y-%m")
        if not months or months[-1][0] != label:
            months.append([label, idx, idx])
        else:
            months[-1][2] = idx
    for label, start_idx, end_idx in months:
        month = int(label.split("-")[1])
        text = label if (start_idx == 0 or month == 1) else "%02d月" % month
        block(ws, 2, 8 + start_idx, 2, 8 + end_idx, text,
              font(8.5, True, "FFFFFF"), BLUE, align("center", "center"))
    ws.row_dimensions[2].height = 20

    block(ws, 3, 1, 3, 7, "计划周", font(9, True, "FFFFFF"), BLUE,
          align("center", "center"))
    for idx, week in enumerate(plan.weeks):
        workdays = Plan.days(week["task"])
        bg = "BFBFBF" if workdays == 0 else ("FFE699" if workdays != 5 else PALE)
        put(ws, 3, 8 + idx, plan.week_label(week), font(6.5, True, "1F1F1F"),
            bg, align("center", "center"), border=False)
        ws.cell(row=3, column=8 + idx).border = HDR_BORDER
    ws.row_dimensions[3].height = 20

    block(ws, 4, 1, 4, 7, "周起始日", font(9, True, "FFFFFF"), BLUE,
          align("center", "center"))
    for idx, week in enumerate(plan.weeks):
        start = plan.grid_start(idx)
        put(ws, 4, 8 + idx, start.strftime("%m-%d"), font(6.5, False, "404040"),
            None, align("center", "center"), border=False)
        ws.cell(row=4, column=8 + idx).border = HDR_BORDER
    ws.row_dimensions[4].height = 16

    headers = ["序号", "任务名称", "阶段", "周次", "开始", "完成", "工期"]
    for col, text in enumerate(headers, start=1):
        put(ws, 5, col, text, font(9, True, "FFFFFF"), BLUE,
            align("center", "center"))
    for idx in range(week_cols):
        put(ws, 5, 8 + idx, None, None, BLUE, None, border=False)
    ws.row_dimensions[5].height = 24

    rows = [{
        "kind": "project", "name": plan.project.get("Name", ""),
        "stage": "—", "week": "W01–W52", "start": plan.start,
        "finish": plan.finish, "days": plan.workdays,
        "s": 0, "e": week_cols - 1, "stage_index": None,
    }]
    for stage in plan.stages:
        weeks = stage["weeks"]
        rows.append({
            "kind": "stage", "name": stage["task"].get("Name", ""),
            "stage": plan.short_stage(stage["task"].get("Name")),
            "week": "%s–%s" % (plan.week_label(weeks[0]), plan.week_label(weeks[-1])),
            "start": as_date(stage["task"].get("Start")),
            "finish": as_date(stage["task"].get("Finish")),
            "days": Plan.days(stage["task"]),
            "s": weeks[0]["index"], "e": weeks[-1]["index"],
            "stage_index": stage["index"],
        })
        for week in weeks:
            for leaf in week["leaves"]:
                rows.append({
                    "kind": "milestone" if leaf.get("Milestone") else "task",
                    "name": leaf.get("Name", ""),
                    "stage": plan.stage_name(stage["index"]),
                    "week": plan.week_label(week),
                    "start": as_date(leaf.get("Start")),
                    "finish": as_date(leaf.get("Finish")),
                    "days": Plan.days(leaf),
                    "s": week["index"], "e": week["index"],
                    "stage_index": stage["index"],
                })

    row = 6
    for item in rows:
        index = item["stage_index"]
        style = STAGE_STYLES[index % len(STAGE_STYLES)] if index is not None else STAGE_STYLES[0]
        kind = item["kind"]

        if kind == "project":
            text_font, bg = font(9, True, "1F1F1F"), PALE
        elif kind == "stage":
            text_font, bg = font(9, True, style["dark"]), style["light"]
        elif kind == "milestone":
            text_font, bg = font(8.5, False, "7F6000"), None
        else:
            text_font, bg = font(8.5), None

        indent = 0 if kind in ("project", "stage") else 2
        name = item["name"]
        if kind == "project":
            name = shorten(name, 96)
        elif kind == "task":
            name = shorten(name, 56)
        elif kind == "milestone":
            name = "◆ " + shorten(name, 54)
        left_values = [row - 5, name, item["stage"], item["week"],
                       item["start"], item["finish"], item["days"]]
        for col, value in enumerate(left_values, start=1):
            if col == 2:
                alignment = align("left", "center", True, indent)
            elif col in (1, 3, 4, 5, 6, 7):
                alignment = align("center", "center")
            else:
                alignment = align("left", "center")
            put(ws, row, col, value, text_font, bg, alignment,
                fmt="yyyy-mm-dd" if col in (5, 6) else None)

        bar_color = NAVY if kind == "project" else style["dark"] if kind == "stage" else style["mid"]
        for col_idx in range(item["s"], item["e"] + 1):
            cell = ws.cell(row=row, column=8 + col_idx)
            if kind == "milestone":
                cell.value = "◆"
                cell.font = font(9, True, style["dark"])
                cell.fill = fill("FFF2CC")
                cell.alignment = align("center", "center", False)
            else:
                cell.fill = fill(bar_color)
        ws.row_dimensions[row].height = 34 if kind == "project" else (24 if kind == "stage" else 18)
        row += 1

    row += 1
    block(ws, row, 1, row, 7, "图例", font(10, True, "FFFFFF"), BLUE,
          align("left", "center", False))
    ws.row_dimensions[row].height = 20
    row += 1
    legend = [
        (STAGE_STYLES[0]["mid"], "任务条（按阶段着色）"),
        (STAGE_STYLES[0]["dark"], "阶段汇总条 / 项目汇总条"),
        ("FFF2CC", "◆ 里程碑（落在完成周）"),
        ("FFE699", "假期折减周（表头）"),
        ("BFBFBF", "整周假期（W09，0 工日）"),
    ]
    for color, label in legend:
        put(ws, row, 1, None, None, color, None, border=True)
        block(ws, row, 2, row, 7, label, font(9), None, align("left", "center", False))
        ws.row_dimensions[row].height = 18
        row += 1

    row += 1
    note = ("说明：横轴为计划周，纵轴为项目、阶段与第 4 层任务；阶段条按周取整并覆盖该阶段全部周次，"
            "任务条与里程碑落在所属周；任务名称过长时以省略号截断，全文见「WBS任务清单」。")
    block(ws, row, 1, row, last_col, note, font(8.5, False, "595959"), None,
          align("left", "center", False))
    ws.row_dimensions[row].height = 24

    ws.freeze_panes = "H6"
    ws.page_setup.fitToWidth = 2
    ws.print_title_cols = "A:G"
    ws.print_area = "A1:%s%d" % (get_column_letter(last_col), row)


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def build(dump_path, out_path, reference_path=None):
    with open(dump_path, encoding="utf-8") as handle:
        dump = json.load(handle)
    reference = None
    if reference_path:
        with open(reference_path, encoding="utf-8") as handle:
            reference = json.load(handle)

    plan = Plan(dump, reference)
    wb = Workbook()
    build_overview(wb, plan)
    build_wbs(wb, plan)
    build_stages(wb, plan)
    build_milestones(wb, plan)
    build_weeks(wb, plan)
    build_gantt(wb, plan)

    wb.properties.title = "项目实施计划（2026.12.14—2027.12.14）"
    wb.properties.subject = "Microsoft Project 计划的 Excel 表达"
    wb.properties.creator = "mpp-to-excel skill"
    wb.properties.description = "由 %s 只读导出" % os.path.basename(dump_path)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    wb.save(out_path)
    print("saved %s" % os.path.abspath(out_path))
    print("sheets: %s" % "、".join(wb.sheetnames))
    print("tasks=%d stages=%d weeks=%d leaves=%d milestones=%d" % (
        len(plan.tasks), len(plan.stages), len(plan.weeks),
        len(plan.leaves), len(plan.milestones)))


def main():
    parser = argparse.ArgumentParser(description="从 .mpp dump JSON 生成实施计划 Excel")
    parser.add_argument("--dump", required=True, help="dump_mpp.py 输出的 JSON")
    parser.add_argument("--out", required=True, help="输出的 .xlsx 路径")
    parser.add_argument("--reference", help="可选参考 JSON（含 stages[].goal）")
    args = parser.parse_args()
    build(args.dump, args.out, args.reference)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
