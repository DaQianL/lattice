# -*- coding: utf-8 -*-
"""
Lattice 压缩机（命令行）。

输入一段文本（文件或字符串），逐句压缩后输出。
保留骨架必需成分（中心词/主语/宾语/连接词），其余按信息权重补足。

用法：
    python compress.py input.txt                       # 默认压到 40%
    python compress.py input.txt --ratio 0.3
    python compress.py --text "Because the road was closed, the bus was delayed."
    python compress.py input.txt --out result.txt --skeleton   # 同时输出骨架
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
import os, sys, re, json
sys.path.insert(0, CODE_DIR)

from serve_ui import analyze_text


def split_sents(text):
    text = re.sub(r"\s+", " ", text).strip()
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def compress_sentence(sent, ratio):
    r = analyze_text(sent)
    if not r or "error" in r:
        return sent, None
    key = str(int(ratio * 100))
    comp = r.get("compressed", {})
    if key in comp:
        return comp[key]["text"], r
    # 比例不在预设档位，取最接近的
    best = min(comp.keys(), key=lambda k: abs(int(k) / 100 - ratio))
    return comp[best]["text"], r


def main():
    args = sys.argv[1:]
    ratio = 0.4
    out_path = None
    show_skel = False
    text = None

    i = 0
    while i < len(args):
        a = args[i]
        if a == "--ratio" and i + 1 < len(args):
            ratio = float(args[i + 1]); i += 2; continue
        if a == "--out" and i + 1 < len(args):
            out_path = args[i + 1]; i += 2; continue
        if a == "--skeleton":
            show_skel = True; i += 1; continue
        if a == "--text" and i + 1 < len(args):
            text = args[i + 1]; i += 2; continue
        if not a.startswith("--"):
            text = open(a, encoding="utf-8", errors="ignore").read()
        i += 1

    if not text:
        print("用法：python compress.py input.txt [--ratio 0.3] [--out out.txt] [--skeleton]")
        return

    sents = split_sents(text)
    print("原文 %d 句，%d 词，目标压缩率 %.0f%%\n" % (
        len(sents), len(text.split()), ratio * 100), flush=True)

    lines, skels = [], []
    tot_in = tot_out = 0
    for k, s in enumerate(sents):
        c, r = compress_sentence(s, ratio)
        # 保留原句末标点，否则多句会拼成词串
        end = s.rstrip()[-1] if s.rstrip() and s.rstrip()[-1] in ".!?" else "."
        lines.append(c + end)
        tot_in += len(s.split()); tot_out += len(c.split())
        if show_skel and r:
            skels.append((s, r["skeleton"], c))
        if (k + 1) % 20 == 0:
            print("  %d/%d" % (k + 1, len(sents)), flush=True)

    result = " ".join(lines)
    print("\n实际压缩：%d → %d 词（%.0f%%）" % (
        tot_in, tot_out, 100 * tot_out / max(tot_in, 1)))

    if show_skel:
        print("\n【逐句骨架】")
        for s, sk, c in skels[:30]:
            print("  原：%s" % s[:70])
            print("  架：%s" % sk)
            print("  压：%s\n" % c)

    if out_path:
        open(out_path, "w", encoding="utf-8").write(result)
        print("\n已写入 %s" % out_path)
    else:
        print("\n【压缩结果】\n" + result[:2000])


if __name__ == "__main__":
    main()
