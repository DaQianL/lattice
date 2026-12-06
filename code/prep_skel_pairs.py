# -*- coding: utf-8 -*-
"""
准备骨架演化训练数据。

任务：给定前一句（骨架 + 语义），预测后一句的主关系类型。

关键设计：输入必须带语义，因为「承接 vs 转折」由内容决定，不由结构决定。
  同一结构：
    "我饿了" → "我去吃饭"     承接
    "我饿了" → "但我不想吃"   转折

数据：维基段落内相邻句（同一行 = 同一段，话题连贯）
特征（前句）：
  区间数 / 各区间角色计数 / 主关系类型 / α 三维 / 词数 / 语义向量 32 维平均
标签（后句）：主关系类型 7 类

输出：data/skel_pairs.npz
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
import os, sys, re, random, json
import numpy as np

sys.path.insert(0, CODE_DIR)
from skeleton import build
from analyze_sentence_mlp import token_vec, LOGIC

BASE = ROOT
SRC = os.path.join(BASE, "data", "corpus2", "1_wiki_big.txt")
OUT = os.path.join(BASE, "data", "skel_pairs.npz")

if len(sys.argv) > 1:
    SRC = sys.argv[1]
if len(sys.argv) > 2:
    OUT = sys.argv[2]

# 维基按「行内相邻句」取；对话语料按「行间相邻句」取
IS_DIALOG = "chat" in os.path.basename(SRC).lower() or "dialog" in os.path.basename(SRC).lower()

TYPES = ["因果", "目的", "承接", "条件", "转折", "让步", "单句"]
ROLES6 = ["原因", "结果", "动作", "目的", "先行", "后续", "让步", "转折", "条件", "主句", "陈述"]
N_PAIRS = 2500


def split_sents(line):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]


def encode(sk, sent):
    """前句 → 固定长度特征向量"""
    if sk is None:
        return None
    nodes = sk["nodes"]
    # 1) 区间数（截到 4）
    n_int = min(len(nodes), 4)
    f_n = [n_int / 4.0]
    # 2) 各角色计数（归一化）
    role_cnt = {r: 0 for r in ROLES6}
    for nd in nodes:
        if nd["role"] in role_cnt:
            role_cnt[nd["role"]] += 1
    tot = max(len(nodes), 1)
    f_role = [role_cnt[r] / tot for r in ROLES6]
    # 3) 主关系类型 one-hot
    mt = sk["edges"][0]["type"] if sk["edges"] else "单句"
    f_rel = [1.0 if mt == t else 0.0 for t in TYPES]
    # 4) α 三维（取自 edges 分数，简化：三类边计数）
    cnt = {t: 0 for t in LOGIC}
    for e in sk["edges"]:
        if e["type"] in cnt:
            cnt[e["type"]] += 1
    s = sum(cnt.values()) or 1
    f_alpha = [cnt[t] / s for t in LOGIC]
    # 5) 词数
    f_len = [len(sent.split()) / 25.0]
    # 6) 语义向量（32 维，来自词向量语义段平均）
    toks = [w for w in sent.split() if w.isalpha()]
    vecs = []
    import spacy
    # 用轻量分词：直接对每个词取向量（不做依存，快）
    from analyze_sentence_mlp import W, Vec
    acc, c = np.zeros(32, dtype=np.float32), 0
    for w in toks:
        k = w.lower()
        if k in W:
            acc += Vec[W[k]][37:69]; c += 1
    sem = (acc / max(c, 1)).tolist()
    return f_n + f_role + f_rel + f_alpha + f_len + sem


def main():
    lines = [l.strip() for l in open(SRC, encoding="utf-8", errors="ignore")]
    pairs = []
    if IS_DIALOG:
        # 对话：每行是一句台词，相邻两行成对
        ok_lines = [l for l in lines if l and 7 <= len(l.split()) <= 25 and l[0].isalpha()]
        for i in range(len(ok_lines) - 1):
            pairs.append((ok_lines[i], ok_lines[i + 1]))
    else:
        for l in lines:
            if not l or l.startswith("="):
                continue
            l = l.replace("@-@", "-")
            ss = split_sents(l)
            for i in range(len(ss) - 1):
                a, b = ss[i], ss[i + 1]
                if 7 <= len(a.split()) <= 25 and 7 <= len(b.split()) <= 25 \
                   and a[0].isupper() and b[0].isupper():
                    pairs.append((a, b))
    print("候选句对 %d" % len(pairs), flush=True)
    random.Random(2026).shuffle(pairs)
    pairs = pairs[:N_PAIRS]
    print("取 %d 对，开始提骨架（较慢）…" % len(pairs), flush=True)

    X, Y, raws = [], [], []
    ok = 0
    for i, (a, b) in enumerate(pairs):
        try:
            sa = build(a, verbose=False)
            sb = build(b, verbose=False)
        except Exception:
            continue
        if sa is None or sb is None:
            continue
        fa = encode(sa, a)
        if fa is None:
            continue
        mt = sb["edges"][0]["type"] if sb["edges"] else "单句"
        X.append(fa); Y.append(TYPES.index(mt))
        raws.append((a, b, sa["skeleton"], sb["skeleton"]))
        ok += 1
        if (i + 1) % 250 == 0:
            print("  %d/%d  有效 %d" % (i + 1, len(pairs), ok), flush=True)

    X = np.array(X, dtype=np.float32)
    Y = np.array(Y, dtype=np.int64)
    np.savez_compressed(OUT, X=X, Y=Y,
                        types=np.array(TYPES),
                        raws=np.array([json.dumps(r, ensure_ascii=False) for r in raws]))
    print("\n已存 %s" % OUT)
    print("样本 %d，特征 %d 维" % (X.shape[0], X.shape[1]))
    import collections
    c = collections.Counter(Y.tolist())
    print("标签分布：")
    for i, t in enumerate(TYPES):
        if c[i]:
            print("  %-4s %4d (%.1f%%)" % (t, c[i], 100 * c[i] / len(Y)))


if __name__ == "__main__":
    main()
