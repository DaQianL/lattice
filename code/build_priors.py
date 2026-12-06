# -*- coding: utf-8 -*-
"""统计两张先验表：R(18×18 角色相容) 与 P(8×8 词类相容)。
窗口内共现 → 条件概率 → 按行最大值缩放到 0~1。
注：role_idx / pos_idx 与 pipeline.py 保持一致，改规则时两处要同步。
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
import os, sys, json, time
import numpy as np
import spacy

CORPUS_DIRS = [LPATH("data", "corpus"), LPATH("data", "corpus2"),
               LPATH("data", "corpus3"), LPATH("data", "corpus4"),
               LPATH("data", "corpus5")]
OUT = LPATH("data", "priors.json")
WINDOW = 8

ROLE_NAMES = ["施事", "受事", "当事", "致事", "主事", "与事", "客事·分事", "数量·程度",
              "工具", "材料", "方式", "时间", "处所", "方向·源点·终点", "范围",
              "原因", "目的", "谓词"]
POS_NAMES = ["指称位", "陈述位", "描摹位", "状貌位", "关系位", "数量位", "指代位", "助语位"]


def pos_idx(t):
    p = t.pos_
    if p in ("NOUN", "PROPN"): return 0
    if p == "VERB": return 1
    if p == "ADJ": return 2
    if p == "ADV": return 3
    if p in ("ADP", "CCONJ", "SCONJ"): return 4
    if p in ("NUM", "DET"): return 5
    if p == "PRON": return 6
    return 7


def role_idx(t):
    dep = t.dep_
    h = t.head.lemma_.lower() if (t.head is not None and t.head is not t) else ""
    if t.pos_ == "VERB" and dep in ("ROOT", "conj"): return 17
    if dep == "nsubj":
        if h in ("be", "seem", "become", "feel", "look", "appear", "remain", "sound"): return 2
        if h in ("make", "cause", "let", "force", "have", "get", "keep"): return 3
        return 0
    if dep == "nsubjpass": return 1
    if dep in ("dobj", "obj"): return 1
    if dep in ("ccomp", "csubj", "csubjpass"): return 6
    if dep in ("iobj", "dative"): return 5
    if dep in ("obl:tmod", "nmod:tmod", "npadvmod"): return 11
    if dep == "pobj":
        hh = t.head.head if (t.head is not None and t.head.head is not None) else None
        if t.head.lemma_.lower() == "of" and hh is not None:
            if hh.pos_ == "NUM" or hh.lemma_.lower() in (
                    "one", "some", "many", "most", "all", "none", "each", "either",
                    "neither", "half", "part", "rest", "number", "lot", "couple",
                    "dozen", "third", "quarter", "plenty", "few", "several", "both"):
                return 6
        if h in ("in", "on", "at", "near", "under", "behind", "inside", "outside", "above", "below"):
            return 12
        if h in ("to", "toward", "towards", "into", "onto", "from", "off"):
            return 13
        if h in ("with", "by", "using", "via", "through"):
            return 8
        if h in ("of", "made"):
            return 9
        if h in ("for",):
            return 16
        if h in ("because", "due", "owing", "since"):
            return 15
        return 14
    if dep == "advcl" and h in ("because", "since", "as"): return 15
    if dep == "acomp" or dep == "oprd": return 4
    if dep == "attr": return 4
    if dep == "amod": return 10
    if dep == "advmod":
        if t.text.lower() in ("yesterday", "today", "tomorrow", "now", "then",
                              "soon", "later", "recently", "already", "still"):
            return 11
        return 10
    if dep == "det": return 7
    if dep == "compound": return 9
    if dep == "nmod": return 14
    return None


CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 800000
nlp = spacy.load("en_core_web_md")

texts = []
for d in CORPUS_DIRS:
    if not os.path.isdir(d):
        continue
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".txt"):
            fp = os.path.join(d, fn)
            txt = open(fp, encoding="utf-8").read()
            if len(txt) >= 500:
                texts.append(txt[:CAP])

chunks = []
for txt in texts:
    for i in range(0, len(txt), 400000):
        chunks.append(txt[i:i + 400000])
print("分块 %d，共 %.1f 百万字符" % (len(chunks), sum(len(c) for c in chunks) / 1e6), flush=True)

R = np.zeros((18, 18), dtype=np.float64)
P = np.zeros((8, 8), dtype=np.float64)
n_pair = 0
t0 = time.time()
for di, doc in enumerate(nlp.pipe(chunks, batch_size=2), 1):
    toks = [(t, role_idx(t), pos_idx(t)) for t in doc if t.is_alpha]
    for a in range(len(toks)):
        ta, ra, pa = toks[a]
        for b in range(a + 1, min(len(toks), a + 1 + WINDOW)):
            tb, rb, pb = toks[b]
            if ra is not None and rb is not None:
                R[ra, rb] += 1; R[rb, ra] += 1
            P[pa, pb] += 1; P[pb, pa] += 1
            n_pair += 1
    if di % 10 == 0:
        print("  %d/%d 块 | 词对 %d | %.0fs" % (di, len(chunks), n_pair, time.time() - t0), flush=True)


def row_norm(M):
    M = M.copy()
    for i in range(M.shape[0]):
        s = M[i].sum()
        if s > 0:
            M[i] /= s
    m = M.max()
    return (M / m) if m > 0 else M


R, P = row_norm(R), row_norm(P)
obj = {"_doc": "窗口 8 内共现 → 行条件概率 → 按全局最大值缩放到 0~1",
       "window": WINDOW, "pairs": int(n_pair),
       "dims": ROLE_NAMES + POS_NAMES,
       "R": [[round(float(x), 4) for x in row] for row in R],
       "P": [[round(float(x), 4) for x in row] for row in P]}
json.dump(obj, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
print("=== 先验表已写 %s | 词对 %d | %.1f KB ===" % (OUT, n_pair, os.path.getsize(OUT) / 1024))

print("\n角色相容表（最相容的三个搭档）：")
for i in range(18):
    top = sorted(range(18), key=lambda j: -R[i][j])[:3]
    print("  %-12s → %s" % (ROLE_NAMES[i],
          " ".join("%s %.2f" % (ROLE_NAMES[j], R[i][j]) for j in top if j != i)))
print("\n词类相容表（最相容的三个搭档）：")
for i in range(8):
    top = sorted(range(8), key=lambda j: -P[i][j])[:3]
    print("  %-8s → %s" % (POS_NAMES[i],
          " ".join("%s %.2f" % (POS_NAMES[j], P[i][j]) for j in top)))
