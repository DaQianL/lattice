# -*- coding: utf-8 -*-
"""跑 SVD：为每种关系学两个向量——u(当发起方) 和 v(当承受方)。
M_k[i][j] = PMI 加权的 "i 是发起、j 是承受" 次数
M_k ≈ U Σ Vᵀ  →  u_i = U[i]√Σ,  v_j = V[j]√Σ
判关系：s_k(i,j) = u_i · v_j（不对称，方向自动出来）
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
import os, sys, json, time, math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds
import spacy
from relations import (CAUSE_SIDE, split_clauses, connective_of,
                       PHRASE_NAMES, LOGIC_NAMES, DEP2PHRASE)

CORPUS_DIRS = [LPATH("data", "corpus"), LPATH("data", "corpus2"),
               LPATH("data", "corpus3"), LPATH("data", "corpus4"),
               LPATH("data", "corpus5")]
META = LPATH("data", "word_vectors_meta.json")
OUT = LPATH("data", "word_svd.npz")
OUT_META = LPATH("data", "word_svd_meta.json")

CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 400000
D = int(sys.argv[2]) if len(sys.argv) > 2 else 16
MIN_SUP = 5
ALL_NAMES = PHRASE_NAMES + LOGIC_NAMES
K = len(ALL_NAMES)

PHRASE_DIR = {"主谓": "child", "动宾": "head", "定中": "child", "状中": "child",
              "动补": "head", "联合": "child", "同位": "child", "连动": "head"}
SKIP_POS = {"AUX", "PART", "DET", "ADP", "CCONJ", "SCONJ", "PRON", "PUNCT", "SYM", "X"}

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
print("分块 %d，共 %.1f 百万字符 | 维数 d=%d" % (len(chunks), sum(len(c) for c in chunks) / 1e6, D), flush=True)

edges = [dict() for _ in range(K)]
t0 = time.time()

for di, doc in enumerate(nlp.pipe(chunks, batch_size=2), 1):
    # ---- 短语关系 ----
    for t in doc:
        if not t.is_alpha or t.head is t:
            continue
        if t.pos_ in SKIP_POS or t.head.pos_ in SKIP_POS:
            continue
        name = DEP2PHRASE.get(t.dep_)
        if not name:
            continue
        k = PHRASE_NAMES.index(name)
        a, b = (t, t.head) if PHRASE_DIR[name] == "child" else (t.head, t)
        ka, kb = a.lemma_.lower(), b.lemma_.lower()
        if ka in WORDS and kb in WORDS and ka != kb:
            key = (WORDS[ka], WORDS[kb])
            edges[k][key] = edges[k].get(key, 0) + 1

    # ---- 逻辑关系 ----
    spans = split_clauses(doc)
    if len(spans) >= 2:
        heads = []
        for sp in spans:
            best, bs = None, -1
            for i in sp:
                tt = doc[i]
                if tt.pos_ in SKIP_POS:
                    continue
                sc = 3 if tt.pos_ == "VERB" else 1 if tt.pos_ == "ADJ" else 0
                if sc > bs:
                    best, bs = i, sc
            heads.append(best if best is not None else sp[0])
        for c in range(len(spans) - 1):
            conn1 = connective_of(doc, spans[c])
            conn2 = connective_of(doc, spans[c + 1])
            for name, w in (conn1 + conn2):
                if name not in LOGIC_NAMES:
                    continue
                k = len(PHRASE_NAMES) + LOGIC_NAMES.index(name)
                h1, h2 = heads[c], heads[c + 1]
                a, b = (doc[h1], doc[h2]) if w in CAUSE_SIDE else (doc[h2], doc[h1])
                ka, kb = a.lemma_.lower(), b.lemma_.lower()
                if ka in WORDS and kb in WORDS and ka != kb:
                    key = (WORDS[ka], WORDS[kb])
                    edges[k][key] = edges[k].get(key, 0) + 1

    if di % 5 == 0:
        print("  标注 %d/%d 块 | %.0fs | 因果边 %d" % (
            di, len(chunks), time.time() - t0, len(edges[8 + LOGIC_NAMES.index("因果")])), flush=True)

print("抽边完成 %.0fs\n开始 SVD" % (time.time() - t0), flush=True)

Us, Vs, SUP = {}, {}, np.zeros((V, K), dtype=np.int32)
report = []

for k, name in enumerate(ALL_NAMES):
    e = edges[k]
    if len(e) < 200:
        report.append((name, 0, 0, 0, "边太少，跳过"))
        print("  [%2d/%d] %-4s 边 %5d 跳过" % (k + 1, K, name, len(e)), flush=True)
        continue
    outdeg, indeg = {}, {}
    total = float(len(e))
    for (h, t), c in e.items():
        outdeg[h] = outdeg.get(h, 0) + c
        indeg[t] = indeg.get(t, 0) + c
    nodes = sorted(set(list(outdeg) + list(indeg)))
    support = {nd: outdeg.get(nd, 0) + indeg.get(nd, 0) for nd in nodes}
    nodes = [nd for nd in nodes if support[nd] >= MIN_SUP]
    if len(nodes) < 30:
        report.append((name, len(nodes), len(e), 0, "有效节点太少"))
        print("  [%2d/%d] %-4s 节点 %5d 跳过" % (k + 1, K, name, len(nodes)), flush=True)
        continue
    idx = {nd: i for i, nd in enumerate(nodes)}
    rr, cc, vv = [], [], []
    for (h, t), c in e.items():
        if h not in idx or t not in idx:
            continue
        pmi = math.log((c * total) / (outdeg[h] * indeg[t] + 1e-9) + 1e-9)
        rr.append(idx[h]); cc.append(idx[t]); vv.append(max(pmi, 0.0) * math.sqrt(c))

    n = len(nodes)
    A = coo_matrix((vv, (rr, cc)), shape=(n, n)).tocsr()
    if A.nnz < 100:
        report.append((name, n, len(e), 0, "有效边太少"))
        print("  [%2d/%d] %-4s 有效边 %d 跳过" % (k + 1, K, name, A.nnz), flush=True)
        continue
    kk = min(D, min(n, n) - 1)
    try:
        u, s, vt = svds(A, k=kk, which="LM")
    except Exception as ex:
        report.append((name, n, len(e), 0, "SVD 失败 %s" % str(ex)[:30]))
        print("  [%2d/%d] %-4s SVD 失败 %s" % (k + 1, K, name, str(ex)[:40]), flush=True)
        continue
    order = np.argsort(-s)
    u, s, vt = u[:, order], s[order], vt[order, :]
    sq = np.sqrt(np.maximum(s, 0))
    Uk = (u * sq).astype(np.float32)          # n × d
    Vk = (vt.T * sq).astype(np.float32)       # n × d

    Ufull = np.zeros((V, kk), dtype=np.float32)
    Vfull = np.zeros((V, kk), dtype=np.float32)
    for node, i in idx.items():
        Ufull[node] = Uk[i]
        Vfull[node] = Vk[i]
        SUP[node, k] = support[node]
    Us[name] = Ufull
    Vs[name] = Vfull

    msg = "解释度 %.2f | 发起前5: %s" % (
        float((s ** 2).sum() / (A.multiply(A).sum() + 1e-9)),
        ", ".join(meta["words"][nodes[i]] for i in np.argsort(-np.linalg.norm(Uk, axis=1))[:5]))
    report.append((name, n, len(e), kk, msg))
    print("  [%2d/%d] %-4s 节点 %5d 边 %6d %s" % (k + 1, K, name, n, len(e), msg), flush=True)

np.savez_compressed(OUT, **Us, **{("V__" + k): v for k, v in Vs.items()})
json.dump({"relations": [r[0] for r in report if r[3] > 0], "d": D, "min_sup": MIN_SUP,
           "note": "s_k(i,j)=U[k][i]·V[k][j]"}, open(OUT_META, "w", encoding="utf-8"), ensure_ascii=False)
print("\n保存 %s (%.1f MB) | 建成的关系统数 %d/%d" % (
    OUT, os.path.getsize(OUT) / 1048576, sum(1 for r in report if r[3] > 0), K))
