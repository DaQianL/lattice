# -*- coding: utf-8 -*-
"""构建 24 个符号场：每个词在每种关系上取一个正负值（正=发起端，负=承受端）。
判两个词：s_k = max(0, -g[i,k]*g[j,k])
只对有"两极"的关系（16 个逻辑关系）建场；8 个短语关系靠角色相容打分。
方法：拉普拉斯谱二分（Fiedler 向量），一次算完，不用梯度下降。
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
from scipy.sparse import coo_matrix
import spacy
from relations import (CONNECTIVES, CAUSE_SIDE, split_clauses, connective_of,
                       LOGIC_NAMES, PHRASE_NAMES, DEP2PHRASE)

CORPUS_DIRS = [LPATH("data", "corpus"), LPATH("data", "corpus2"),
               LPATH("data", "corpus3"), LPATH("data", "corpus4"),
               LPATH("data", "corpus5")]
META = LPATH("data", "word_vectors_meta.json")
OUT_FIELD = LPATH("data", "word_fields.npy")
OUT_META = LPATH("data", "word_fields_meta.json")

CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
MIN_NODE_SUP = 8          # 进图门槛：至少参与 8 次该关系
K = len(PHRASE_NAMES) + len(LOGIC_NAMES)    # 24
ALL_NAMES = PHRASE_NAMES + LOGIC_NAMES

# 短语关系里"发起端"取谁（child=依附词，head=中心词）；联合/同位对称，取 child→head
PHRASE_DIR = {
    "主谓": "child", "动宾": "head", "定中": "child", "状中": "child",
    "动补": "head", "联合": "child", "同位": "child", "连动": "head",
}

meta = json.load(open(META, encoding="utf-8"))
WORDS = {w: i for i, w in enumerate(meta["words"])}
V = len(WORDS)

nlp = spacy.load("en_core_web_md")
texts = []
for d in CORPUS_DIRS:
    if not os.path.isdir(d):
        continue
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".txt"):
            p = os.path.join(d, fn)
            t = open(p, encoding="utf-8").read()
            if len(t) >= 500:
                texts.append(t[:CAP])
chunks = []
for t in texts:
    for i in range(0, len(t), 400000):
        chunks.append(t[i:i + 400000])
print("分块 %d，共 %.1f 百万字符" % (len(chunks), sum(len(c) for c in chunks) / 1e6), flush=True)

# 有向计数：edges[k] = {(h, t): count}
edges = [dict() for _ in range(K)]
t0 = time.time()

for di, doc in enumerate(nlp.pipe(chunks, batch_size=2), 1):
    # ---- 短语关系：直接取依存弧，句内全部 ----
    for t in doc:
        if not t.is_alpha or t.head is t:
            continue
        name = DEP2PHRASE.get(t.dep_)
        if not name:
            continue
        k = PHRASE_NAMES.index(name)
        head, child = t.head, t
        a, b = (child, head) if PHRASE_DIR[name] == "child" else (head, child)
        ka, kb = a.lemma_.lower(), b.lemma_.lower()
        if ka in WORDS and kb in WORDS and ka != kb:
            key = (WORDS[ka], WORDS[kb])
            edges[k][key] = edges[k].get(key, 0) + 1

    # ---- 逻辑关系：跨分句 + 连接词 ----
    spans = split_clauses(doc)
    if len(spans) < 2:
        continue
    heads = []
    for sp in spans:
        best, bs = None, -1
        for i in sp:
            t = doc[i]
            sc = (2 if t.pos_ in ("VERB", "AUX") else 1 if t.pos_ == "ADJ" else 0)
            if sc > bs:
                best, bs = i, sc
        heads.append(best)
    for c in range(len(spans) - 1):
        conn1 = connective_of(doc, spans[c])
        conn2 = connective_of(doc, spans[c + 1])
        if not conn1 and not conn2:
            continue
        for name, w in (conn1 + conn2):
            if name not in LOGIC_NAMES:
                continue
            k = len(PHRASE_NAMES) + LOGIC_NAMES.index(name)
            h1, h2 = heads[c], heads[c + 1]
            if w in CAUSE_SIDE:
                a, b = doc[h1], doc[h2]          # 前句是发起端
            else:
                a, b = doc[h2], doc[h1]          # 连接词在后句 → 后句发起
            ka, kb = a.lemma_.lower(), b.lemma_.lower()
            if ka in WORDS and kb in WORDS and ka != kb:
                key = (WORDS[ka], WORDS[kb])
                edges[k][key] = edges[k].get(key, 0) + 1

    if di % 10 == 0:
        print("  %d/%d 块 | %.0fs | 边数 短语%s 逻辑%s" % (
            di, len(chunks), time.time() - t0,
            [len(e) for e in edges[:8]], [len(e) for e in edges[8:12]]), flush=True)

field = np.zeros((V, K), dtype=np.float32)
support = np.zeros((V, K), dtype=np.int32)
report = []

for k, name in enumerate(ALL_NAMES):
    e = edges[k]
    if len(e) < 50:
        report.append((name, 0, 0, "样本太少，跳过"))
        continue
    rows, cols, vals = [], [], []
    outdeg, indeg = {}, {}
    for (h, t), c in e.items():
        rows += [h, t]; cols += [t, h]; vals += [c, c]
        outdeg[h] = outdeg.get(h, 0) + c
        indeg[t] = indeg.get(t, 0) + c
    nodes = sorted(set(rows))
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    if n < 20:
        report.append((name, n, 0, "节点太少，跳过"))
        continue
    A = coo_matrix((vals, ([idx[r] for r in rows], [idx[c] for c in cols])),
                   shape=(n, n)).tocsr()
    d = np.asarray(A.sum(axis=1)).ravel()
    d[d == 0] = 1.0
    Dm = 1.0 / np.sqrt(d)
    An = A.multiply(Dm[:, None]).multiply(Dm[None, :]).tocsr()   # 归一化邻接
    # Fiedler = 第二特征向量。用"投影掉第一特征向量后的幂迭代"求，次数可控
    v1 = Dm / np.linalg.norm(Dm)
    x = np.random.default_rng(0).standard_normal(n)
    x -= v1 * (v1 @ x)
    x /= np.linalg.norm(x) + 1e-12
    for _ in range(300):
        y = An @ x
        y -= v1 * (v1 @ y)
        nr = np.linalg.norm(y)
        if nr < 1e-12:
            break
        y /= nr
        if np.linalg.norm(y - x) < 1e-7:
            x = y
            break
        x = y
    f = x

    # 方向锚：让 (出度 - 入度) 为正的词取正值，避免全局翻转
    anchor = 0.0
    for node, i in idx.items():
        o, ii = outdeg.get(node, 0), indeg.get(node, 0)
        anchor += (o - ii) * f[i]
    if anchor < 0:
        f = -f
    f = f / (np.abs(f).max() + 1e-9)

    for node, i in idx.items():
        sup = outdeg.get(node, 0) + indeg.get(node, 0)
        support[node, k] = sup
        if sup >= MIN_NODE_SUP:
            field[node, k] = f[i]
    msg = "ok  正: %s | 负: %s" % (
        ", ".join(meta["words"][nodes[i]] for i in np.argsort(-f)[:3]),
        ", ".join(meta["words"][nodes[i]] for i in np.argsort(f)[:3]))
    report.append((name, n, len(e), msg))
    print("  [%d/%d] %-4s 节点 %5d 边 %7d  %s" % (k + 1, K, name, n, len(e), msg), flush=True)

np.save(OUT_FIELD, field)
json.dump({"relations": ALL_NAMES, "min_sup": MIN_NODE_SUP,
           "note": "s_k(i,j)=max(0, -g[i,k]*g[j,k])；support 低于门槛的为 0（判不出）"},
          open(OUT_META, "w", encoding="utf-8"), ensure_ascii=False)

print("\n=== 符号场构建结果 ===")
for name, n, e, msg in report:
    print("  %-6s 节点 %5d 边 %6d  %s" % (name, n, e, msg))
print("\n保存: %s (%d 词 × %d 关系)" % (OUT_FIELD, V, K))
