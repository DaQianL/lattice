# -*- coding: utf-8 -*-
"""重新生成 DATA_MANIFEST.md（按当前磁盘实际内容，含 sha256 前 16 位）。"""
import hashlib
import io
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.environ.get("LATTICE_SRC", "")  # 可选：原始工程目录，用于列出「未随包」项；不设则跳过

INCLUDE_DIRS = ["code", "tools", "data", "figures", "metrics", "logs", "PART4_对话原文"]
TOP_FILES = ["README.md", "PART1_已打通的路.md", "PART2_踩坑与错误示范.md",
             "PART3_生成部分设想与未解问题.md", "NOTICE.md", "LICENSE",
             "LICENSE-DOCS.md", "requirements.txt", ".gitignore"]
SKIP_DIRS = {"__pycache__", "dist", ".git"}


def sha16(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def human(n):
    return "%.1f KB" % (n / 1024.0) if n < 1024 * 1024 else "%.1f MB" % (n / 1048576.0)


def rows(base, rel_prefix=""):
    out = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, ROOT).replace("\\", "/")
            out.append((rel, human(os.path.getsize(p)), sha16(p)))
    return sorted(out)


def main():
    lines = []
    lines.append("# 数据与代码清单（DATA_MANIFEST）\n")
    lines.append("本文件由 `tools/gen_manifest.py` 按磁盘实际内容生成，可随时重跑刷新。\n")
    lines.append("- 校验值 = sha256 前 16 位")
    lines.append("- 「随包」= 已随本仓库分发；「否」= 体积过大或**不可再分发**（见 `NOTICE.md`），"
                 "本文件只记录其原始大小与校验值\n")
    lines.append("| 路径 | 大小 | sha256[:16] | 随包 |")
    lines.append("|---|---|---|---|")

    total = 0
    for f in TOP_FILES:
        p = os.path.join(ROOT, f)
        if os.path.exists(p):
            sz = os.path.getsize(p)
            total += sz
            lines.append("| `%s` | %s | `%s` | 是 |" % (f, human(sz), sha16(p)))

    for d in INCLUDE_DIRS:
        base = os.path.join(ROOT, d)
        if not os.path.isdir(base):
            continue
        for rel, size, h in rows(base):
            total += os.path.getsize(os.path.join(ROOT, rel))
            lines.append("| `%s` | %s | `%s` | 是 |" % (rel, size, h))

    # 未随包：原工程里存在但本仓库没有的
    missing = []
    if os.path.isdir(SRC):
        for dirpath, dirnames, filenames in os.walk(os.path.join(SRC, "data")):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("_"))
            for fn in sorted(filenames):
                p = os.path.join(dirpath, fn)
                rel = os.path.relpath(p, SRC).replace("\\", "/")
                if os.path.exists(os.path.join(ROOT, rel)):
                    continue
                missing.append((rel, human(os.path.getsize(p)), sha16(p)))
        for rel, size, h in sorted(missing):
            lines.append("| `%s` | %s | `%s` | 否 |" % (rel, size, h))

    lines.append("")
    lines.append("合计：随包 %s，未随包 %d 个文件。" % (human(total), len(missing)))
    lines.append("")
    lines.append("## 未随包内容的获取方式\n")
    lines.append("- 语料：`code/fetch_corpus.py`、`code/fetch_more.py`（维基、新闻、影评、圣经、歌词、法律、医学等）。")
    lines.append("- **影视对白（`data/corpus4/19_movie_chat.txt`，OPUS/OpenSubtitles 系）已主动移除**："
                 "字幕版权归各字幕作者，不宜再分发。文档中引用它的评测数字（骨架演化 0.191 等）保留，"
                 "复现需自行从 OPUS 取得该语料。")
    lines.append("- 知识图谱三元组原始文件：曾放在 `data/_kg`（1.3 GB），由 `code/build_paper_kb.py`、"
                 "`build_relfn*.py` 消费；本包已含其产物 `data/kg_pairs.json` 与 `data/kg_sem_vec.npy`。")
    lines.append("- Python 环境见 `requirements.txt`。**numpy 必须 < 2.0**，否则 spaCy/thinc 无法运行。")

    out = os.path.join(ROOT, "DATA_MANIFEST.md")
    io.open(out, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("写出 %s：随包 %s / %d 项，未随包 %d 项" % (out, human(total), len(lines) - 20, len(missing)))


if __name__ == "__main__":
    main()
