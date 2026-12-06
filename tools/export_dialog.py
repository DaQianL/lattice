# -*- coding: utf-8 -*-
"""
导出本项目（从 2026-12-03 21:44「自研中文统计概率替代注意力 完整架构总方案」起）
到本轮结束的全部对话原文。

来源：WorkBuddy 会话日志 jsonl（原始文件不改动）
    C:\\Users\\Lenovo\\.workbuddy\\projects\\c-Users-Lenovo-WorkBuddy-2026-11-30-16-54-45\\
        b0881b10-bb4b-4c8f-8fcc-23bf7d85a82f.jsonl

导出规则（如实，不改写内容）：
  · user / assistant 的可见文本：原文照抄
  · 系统注入块（system-reminder / cb_summary / conversation_history_summary /
    task-notification / user_info 等）：折叠为一行标注，不计入"对话原文"
  · 工具调用：保留一行「[工具调用 #n 名称] 参数摘要」
  · 工具返回：保留前 TOOL_KEEP 字符 + 省略说明（完整内容在原始 jsonl）
  · AI 内部推理（reasoning）：单独导出到附录卷，不混入正文

用法：
    python export_dialog.py
"""

# --- 路径引导（开源版）：自动定位仓库根目录，不再依赖固定安装位置 ---
import os as _os
ROOT = _os.environ.get("LATTICE_ROOT") or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
CODE_DIR = _os.path.join(ROOT, "code")
if CODE_DIR not in __import__("sys").path:
    __import__("sys").path.insert(0, CODE_DIR)


def LPATH(*parts):
    """拼出仓库内的绝对路径：LPATH("data", "x.json") -> <repo>/data/x.json"""
    return _os.path.join(ROOT, *parts)
# --- 路径引导结束 ---
import json, os, re, datetime, sys

SRC = (r"C:\Users\Lenovo\.workbuddy\projects"
       r"\c-Users-Lenovo-WorkBuddy-2026-11-30-16-54-45"
       r"\b0881b10-bb4b-4c8f-8fcc-23bf7d85a82f.jsonl")
OUT = LPATH("PART4_对话原文")
TOOL_KEEP = 400          # 工具返回保留字符数
START_MARK = "自研中文统计概率替代注意力"   # 项目起点标记（第一条含此串的用户消息）
VOLUME_CHARS = 180000    # 每卷大约字数


def ts_str(ms):
    return datetime.datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M:%S")


SYS_BLOCKS = [
    (r"<system-reminder[\s\S]*?</system-reminder>", "系统注入：上下文/环境提醒"),
    (r"<cb_summary>[\s\S]*?</cb_summary>", "系统注入：历史对话压缩摘要"),
    (r"<conversation_history_summary>[\s\S]*?</conversation_history_summary>",
     "系统注入：历史对话压缩摘要"),
    (r"<task-notification>[\s\S]*?</task-notification>", "系统注入：后台任务通知"),
    (r"<user_query>", ""), (r"</user_query>", ""),
]


def clean_user(txt):
    notes = []
    for pat, label in SYS_BLOCKS:
        def rep(m):
            if label:
                notes.append(label)
                return ""
            return ""
        txt = re.sub(pat, rep, txt)
    txt = txt.strip()
    # 图片本地路径标记压缩
    txt = re.sub(r"<image_local_path>[\s\S]*?</image_local_path>", "", txt)
    txt = re.sub(r"@image#\d+:", "[图片] ", txt)
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt, notes


def load():
    items = []
    with open(SRC, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            t = d.get("type")
            if t not in ("message", "function_call", "function_call_result", "reasoning"):
                continue
            d["_line"] = ln
            items.append(d)
    items.sort(key=lambda d: (d.get("timestamp", 0), d["_line"]))
    return items


def text_of(d):
    c = d.get("content")
    if isinstance(c, str):
        return c
    out = []
    if isinstance(c, list):
        for p in c:
            if p.get("type") in ("input_text", "output_text", "text"):
                out.append(p.get("text", ""))
            elif p.get("type") == "image_blob_ref":
                out.append("[图片内容引用]")
            elif p.get("type") == "tool_use":
                out.append("[tool_use %s]" % p.get("name"))
    return "\n".join(out)


def main():
    items = load()
    # 定位项目起点
    start_idx = None
    for i, d in enumerate(items):
        if d.get("type") == "message" and d.get("role") == "user":
            txt = text_of(d)
            if START_MARK in txt:
                start_idx = i
                break
    if start_idx is None:
        print("未找到项目起点标记，导出全部")
        start_idx = 0
    items = items[start_idx:]
    print("起点行号 %d，共 %d 条记录" % (items[0]["_line"], len(items)))

    body, appendix = [], []
    n_user = n_asst = n_tool = n_reason = 0
    turn = 0
    for d in items:
        t = d.get("type")
        when = ts_str(d.get("timestamp", 0))
        if t == "message":
            role = d.get("role")
            raw = text_of(d)
            if role == "user":
                txt, notes = clean_user(raw)
                if not txt:
                    continue
                turn += 1
                n_user += 1
                body.append("\n\n---\n\n### 第 %d 轮 · 用户 · %s\n\n%s" % (turn, when, txt))
                if notes:
                    uniq = sorted(set(notes))
                    body.append("\n\n> （本条另含 %s，已折叠）" % "、".join(uniq))
            else:
                if not raw.strip():
                    continue
                n_asst += 1
                body.append("\n\n**AI · %s**\n\n%s" % (when, raw.strip()))
        elif t == "function_call":
            n_tool += 1
            name = d.get("name") or d.get("toolName") or "?"
            args = d.get("arguments") or d.get("input") or ""
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            args = re.sub(r"\s+", " ", args)[:300]
            body.append("\n\n`[工具调用 #%d] %s` %s" % (n_tool, name, args))
        elif t == "function_call_result":
            r = d.get("output") or d.get("content") or ""
            if isinstance(r, dict):
                r = r.get("text") or json.dumps(r, ensure_ascii=False)
            if isinstance(r, list):
                r = "\n".join(p.get("text", "") for p in r if isinstance(p, dict))
            if not isinstance(r, str):
                r = json.dumps(r, ensure_ascii=False)
            r = r.strip()
            if not r:
                continue
            short = r[:TOOL_KEEP].replace("\n", " ⏎ ")
            body.append("\n\n`[工具返回 #%d · %s]` %s%s" % (
                n_tool, d.get("name", "?"), short,
                " …（已截断，完整见原始 jsonl）" if len(r) > TOOL_KEEP else ""))
        elif t == "reasoning":
            r = d.get("rawContent") or d.get("content") or ""
            if isinstance(r, list):
                r = "\n".join(p.get("text", "") for p in r if isinstance(p, dict))
            if not isinstance(r, str) or not r.strip():
                continue
            n_reason += 1
            appendix.append("\n\n---\n\n**推理记录 #%d · %s**\n\n%s" % (n_reason, when, r.strip()))

    head = ("# Lattice 项目 · 对话原文（第四部分）\n\n"
            "- 起点：2026-12-03 21:44 用户提出「自研中文统计概率替代注意力 完整架构总方案」\n"
            "- 终点：本轮（2026-12-06）开源整理\n"
            "- 原始日志：`%s`\n"
            "- 记录条数：用户消息 %d 条，AI 回复 %d 条，工具调用 %d 次，AI 内部推理 %d 条\n"
            "- 说明：对话原文一字未改；系统注入块（环境提醒、历史摘要、后台任务通知）已折叠标注；\n"
            "  工具返回只保留前 %d 字符，完整内容见原始 jsonl。\n"
            "- 附录卷另存 AI 内部推理记录（reasoning），不属于可见对话。\n"
            % (SRC, n_user, n_asst, n_tool, n_reason, TOOL_KEEP))

    # 分卷
    def write_volumes(blocks, prefix, title):
        vols, cur, size = [], [], 0
        for b in blocks:
            if size + len(b) > VOLUME_CHARS and cur:
                vols.append(cur); cur, size = [], 0
            cur.append(b); size += len(b)
        if cur:
            vols.append(cur)
        paths = []
        for i, v in enumerate(vols, 1):
            p = os.path.join(OUT, "%s_%02d.md" % (prefix, i))
            with open(p, "w", encoding="utf-8") as f:
                f.write("# %s（第 %d/%d 卷）\n\n" % (title, i, len(vols)))
                f.write(head if i == 1 else "> 承接上一卷。统计信息见第 1 卷卷首。\n")
                f.write("".join(v))
            paths.append((p, os.path.getsize(p)))
        return paths

    p1 = write_volumes(body, "对话原文", "Lattice 项目 · 对话原文")
    p2 = write_volumes(appendix, "附录_AI内部推理", "Lattice 项目 · 附录：AI 内部推理记录")

    print("正文卷：")
    for p, s in p1:
        print("   %s  %.1f KB" % (p, s / 1024))
    print("附录卷：")
    for p, s in p2:
        print("   %s  %.1f KB" % (p, s / 1024))
    print("统计：用户 %d / AI %d / 工具 %d / 推理 %d" % (n_user, n_asst, n_tool, n_reason))


if __name__ == "__main__":
    main()
