# -*- coding: utf-8 -*-
"""只读导出 Microsoft Project .mpp 的任务树到 JSON。

用法:
    python dump_mpp.py <in.mpp> <out.json> [--visible]

安全约束：以只读方式打开，结束时 FileClose(0)，绝不保存源文件。
"""
import argparse
import json
import os
import sys

import pythoncom
import win32com.client as win32

FIELD_NAMES = [
    "Name", "OutlineLevel", "OutlineNumber", "Duration", "Start", "Finish",
    "Milestone", "Summary", "Manual", "ConstraintType", "ConstraintDate",
    "Critical", "TotalSlack", "FreeSlack", "Predecessors", "Successors",
    "ResourceNames", "Calendar", "Notes", "Type", "EffortDriven", "Active",
    "PercentComplete", "Deadline",
]


def fmt(value):
    """把 COM 返回值转成 JSON 友好的类型。"""
    if value is None:
        return None
    if hasattr(value, "strftime"):
        return value.strftime("%Y-%m-%d %H:%M")
    return value


def dump(src, dst, visible=False):
    src = os.path.abspath(src)
    if not os.path.isfile(src):
        raise SystemExit("源文件不存在：%s" % src)

    pythoncom.CoInitialize()
    app = win32.Dispatch("MSProject.Application")
    opened = False
    try:
        app.Visible = bool(visible)
        app.DisplayAlerts = 0
        # FileOpenEx(Name, ReadOnly, Type, Merge, Password, WritePassword, FormatID, ...)
        app.FileOpenEx(src, True, 0, False, "", "", False, "", "", "MSProject.mpp")
        opened = True
        proj = app.ActiveProject

        tasks = []
        for task in proj.Tasks:
            if task is None:
                continue
            row = {"UID": task.UniqueID, "ID": task.ID}
            for field in FIELD_NAMES:
                try:
                    row[field] = fmt(getattr(task, field))
                except Exception as exc:  # noqa: BLE001
                    row[field] = None
                    row[field + "_error"] = "%s: %s" % (type(exc).__name__, exc)
            tasks.append(row)

        info = {
            "file": src,
            "project_name": proj.Name,
            "project_start": fmt(proj.ProjectStart),
            "project_finish": fmt(proj.ProjectFinish),
            "status_date": fmt(getattr(proj, "StatusDate", None)),
            "current_date": fmt(getattr(proj, "CurrentDate", None)),
            "task_count": proj.Tasks.Count,
            "summary_count": sum(1 for t in tasks if t.get("Summary")),
            "milestone_count": sum(1 for t in tasks if t.get("Milestone")),
            "manual_count": sum(1 for t in tasks if t.get("Manual")),
            "tasks": tasks,
        }

        resources = []
        try:
            for res in proj.Resources:
                if res is None:
                    continue
                resources.append({"UID": res.UniqueID, "Name": res.Name, "Type": res.Type})
        except Exception as exc:  # noqa: BLE001
            info["resource_error"] = "%s: %s" % (type(exc).__name__, exc)
        info["resources"] = resources

        with open(dst, "w", encoding="utf-8") as handle:
            json.dump(info, handle, ensure_ascii=False, indent=1)

        print("OK tasks=%d summary=%d milestone=%d" % (
            info["task_count"], info["summary_count"], info["milestone_count"]))
        print("project %s -> %s" % (info["project_start"], info["project_finish"]))
        print("written %s" % os.path.abspath(dst))
    finally:
        if opened:
            try:
                app.FileClose(0)  # pjDoNotSave
            except Exception:  # noqa: BLE001
                pass
        try:
            app.Quit(0)
        except Exception:  # noqa: BLE001
            pass


def main():
    parser = argparse.ArgumentParser(description="只读导出 .mpp 任务树为 JSON")
    parser.add_argument("src", help="输入的 .mpp 文件")
    parser.add_argument("dst", help="输出的 JSON 文件")
    parser.add_argument("--visible", action="store_true", help="显示 Project 窗口（默认隐藏）")
    args = parser.parse_args()
    dump(args.src, args.dst, args.visible)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
