# -*- coding: utf-8 -*-
"""
生成回路对比实验：同一候选集下，三种排序函数谁更准。

任务：给半句（缺最后一个实词），预测该填什么。

候选召回（三方案共用）：
    取最后一个分句所有词向量的平均作为上下文 ctx，
    按 cos(v, ctx) 从全词表取 top-N（过滤功能词）。保证有正确答案在里面。

三种排序：
    C  纯语义      score = cos(v, ctx)                      （基线）
    A  权重排序    score = w_v[k] · cos(v, ctx)              （把词级权重当候选排序）
    B  角色适配    score = f_k(head, v) · cos(v, ctx)        （把关系函数当角色适配度）

k 由骨架的连接词决定（因果/目的/承接），无连接词时取 f_k 最大类。

用法：
    python generate_demo.py
    python generate_demo.py --topn 300 --topk 8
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
import numpy as np, sys

sys.path.insert(0, CODE_DIR)
from analyze_sentence_mlp import (nlp, token_vec, mlp_scores, Vec, WORDS,
                                  FUNC_WORDS, LOGIC, CONN, LOGIC_ALL)
from relations import split_clauses

BASE = ROOT
WIDX = {w: i for i, w in enumerate(WORDS)}
WV4 = np.load(BASE + r"\data\word_weights_v4.npy")      # (V,3) 词级权重
# 语义段：Vec = [37维角色/词类/形态][32维语义][6维画像][6维句法]
# 余弦必须只用语义段，否则会被形态特征主导（felt 召回 feel/feeling）
SEM = slice(37, 69)
VSEM = Vec[:, SEM]
VSNORM = np.linalg.norm(VSEM, axis=1) + 1e-8

TESTS = [
    ("Because the road was closed, the bus was", "因果", {"delayed", "cancelled", "stopped", "late"}),
    ("She ate a lot, so she felt", "因果", {"sick", "full", "bad", "tired"}),
    ("Although it was raining, we went", "让步", {"out", "outside", "ahead"}),
    ("He worked hard but", "转折", {"failed", "lost", "could", "did"}),
    ("The company fired him, so he", "因果", {"sued", "left", "angry", "quit"}),
    ("After the rain stopped, we went for a", "承接", {"walk", "run", "drive", "hike"}),
    ("The dog barked at the", "无", {"stranger", "man", "cat", "postman"}),
]


def detect_k(prefix):
    """从已给部分判关系类型，返回 (名字, k索引)"""
    lem = [t.lemma_.lower() for t in nlp(prefix)]
    for name in LOGIC_ALL:
        if any(w in CONN[name] for w in lem):
            if name in LOGIC:
                return name, LOGIC.index(name)
            return name, 0                      # 条件/转折/让步 借因果类
    return "无", 0


def candidates(prefix, topn=200):
    doc = nlp(prefix)
    toks = [t for t in doc if t.is_alpha and not t.is_space]
    if not toks:
        return None
    spans = split_clauses(doc)
    last = spans[-1] if spans else [t.i for t in toks]
    ids = [k for k, t in enumerate(toks) if t.i in last] or list(range(len(toks)))
    vecs = np.array([token_vec(toks[i])[0][SEM] for i in ids], dtype=np.float32)
    ctx = vecs.mean(0)
    ctx /= (np.linalg.norm(ctx) + 1e-8)
    sims = (VSEM @ ctx) / VSNORM
    mask = np.array([w not in FUNC_WORDS and len(w) > 1 for w in WORDS])
    sims = np.where(mask, sims, -9.0)
    order = np.argsort(-sims)[:topn]
    # 中心词：取最后一个实词（跳过功能词），否则 f_k 的 head 会变成 the/a
    hd = None
    for i in reversed(ids):
        if toks[i].lemma_.lower() not in FUNC_WORDS:
            hd = toks[i]; break
    if hd is None:
        hd = toks[ids[-1]]
    return order, sims[order], token_vec(hd)[0], hd.text


def rank(prefix, topn=200):
    name, k = detect_k(prefix)
    out = candidates(prefix, topn)
    if out is None:
        return None
    order, sims, hvec, head = out
    # A：词级权重
    wa = WV4[order, k]
    wa = (wa - wa.min()) / (wa.max() - wa.min() + 1e-9)
    # B：关系函数 f_k(head, v)
    fb = np.array([float(mlp_scores(hvec, Vec[j])[k]) for j in order], dtype=np.float32)
    fb = (fb - fb.min()) / (fb.max() - fb.min() + 1e-9)
    sc = (sims - sims.min()) / (sims.max() - sims.min() + 1e-9)
    return {"rel": name, "head": head,
            "C": np.argsort(-sc), "A": np.argsort(-(wa * sc)), "B": np.argsort(-(fb * sc)),
            "order": order, "sc": sc, "wa": wa, "fb": fb}


def hit(names, gold):
    for i, w in enumerate(names):
        if w in gold:
            return i + 1
    return None


if __name__ == "__main__":
    topn, topk = 200, 8
    for a in sys.argv[1:]:
        if a.startswith("--topn="): topn = int(a.split("=")[1])
        if a.startswith("--topk="): topk = int(a.split("=")[1])

    stat = {"C": [], "A": [], "B": []}
    print("候选池 top-%d，每句取 top-%d\n" % (topn, topk))
    for prefix, gold_rel, gold in TESTS:
        r = rank(prefix, topn)
        if r is None:
            continue
        print("=" * 88)
        print("半句：%s ___" % prefix)
        print("关系：%s   上下文中心词：%s   标准答案：%s" % (r["rel"], r["head"], "/".join(sorted(gold))))
        for tag, label in (("C", "纯语义"), ("A", "权重排序"), ("B", "角色适配")):
            idx = r[tag][:topk]
            names = [WORDS[r["order"][j]] for j in idx]
            h = hit(names, gold)
            if h: stat[tag].append(h)
            mark = "★命中第%d" % h if h else "未中"
            print("  %s %-6s %s   [%s]" % (tag, label, " ".join(names), mark))
        print()
    print("=" * 88)
    print("命中情况（%d 句，取 top-%d）：" % (len(TESTS), topk))
    for tag, label in (("C", "纯语义"), ("A", "权重排序"), ("B", "角色适配")):
        v = stat[tag]
        print("  %s %-6s 命中 %d/%d   平均名次 %.1f" % (
            tag, label, len(v), len(TESTS), (np.mean(v) if v else 0)))
