# -*- coding: utf-8 -*-
"""
探索：相邻两句的骨架之间，有没有可预测的关系？

做法：
  取 movie_chat 里相邻的两句（都跑得出骨架的）
  分别提骨架，取各自的主关系类型
  统计「前句类型 → 后句类型」的转移矩阵

如果转移矩阵明显偏离均匀分布，说明骨架演化有规律，值得训。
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
import os, sys, random
from collections import Counter, defaultdict

sys.path.insert(0, CODE_DIR)
from skeleton import build

P = LPATH("data", "corpus4", "19_movie_chat.txt")
N_PAIRS = 300
TYPES = ["因果", "目的", "承接", "条件", "转折", "让步", "单句"]


def main_type(sk):
    if not sk or not sk.get("edges"):
        return "单句"
    return sk["edges"][0]["type"]


def main():
    lines = [l.strip() for l in open(P, encoding="utf-8", errors="ignore") if l.strip()]
    pairs = []
    for i in range(len(lines) - 1):
        a, b = lines[i], lines[i + 1]
        if 6 <= len(a.split()) <= 22 and 6 <= len(b.split()) <= 22:
            pairs.append((a, b))
    random.Random(7).shuffle(pairs)
    pairs = pairs[:N_PAIRS]
    print("候选对 %d，取 %d 对\n" % (len(pairs), len(pairs)), flush=True)

    trans = defaultdict(Counter)
    prev_c = Counter()
    next_c = Counter()
    ok = 0
    for k, (a, b) in enumerate(pairs):
        sa = build(a, verbose=False)
        sb = build(b, verbose=False)
        if sa is None or sb is None:
            continue
        ta, tb = main_type(sa), main_type(sb)
        trans[ta][tb] += 1
        prev_c[ta] += 1
        next_c[tb] += 1
        ok += 1
        if (k + 1) % 50 == 0:
            print("  已处理 %d/%d" % (k + 1, len(pairs)), flush=True)

    print("\n有效 %d 对\n" % ok)
    print("【前句关系分布】")
    for t in TYPES:
        if prev_c[t]:
            print("  %-4s %3d  (%.1f%%)" % (t, prev_c[t], 100 * prev_c[t] / ok))
    print("\n【后句关系分布】")
    for t in TYPES:
        if next_c[t]:
            print("  %-4s %3d  (%.1f%%)" % (t, next_c[t], 100 * next_c[t] / ok))

    print("\n【转移矩阵】行=前句，列=后句（行内百分比）")
    head = "前\\后  " + "".join("%-7s" % t for t in TYPES)
    print(head)
    for t in TYPES:
        if not prev_c[t]:
            continue
        row = trans[t]
        tot = sum(row.values())
        cells = "".join("%-7s" % ("%.0f%%" % (100 * row[x] / tot) if row[x] else "·")
                        for x in TYPES)
        print("%-6s %s (n=%d)" % (t, cells, tot))

    # 简单基线：如果永远猜最常见的后句类型，准确率多少
    top = next_c.most_common(1)[0]
    print("\n基线：永远猜「%s」→ 准确率 %.1f%%" % (top[0], 100 * top[1] / ok))
    # 随机猜
    print("随机猜 7 类 → 准确率 %.1f%%" % (100 / len([t for t in TYPES if next_c[t]])))


if __name__ == "__main__":
    main()
