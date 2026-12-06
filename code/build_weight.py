# -*- coding: utf-8 -*-
"""24 个权重函数的拟合。
标签 y_k(i) = 这个词在第 k 类关系上的加权承载量（PMI 加权度数，按句归一）
特征 x_i     = 37维角色 + 位置 + 词频 + 句法结构（推理时都算得出）
模型         = 线性（Ridge 闭式解），24 个输出一起拟合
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
import os, sys, json, time, math, random
import numpy as np
import spacy
from relations import (CAUSE_SIDE, split_clauses, connective_of,
                       PHRASE_NAMES, LOGIC_NAMES, DEP2PHRASE)

CORPUS_DIRS = [LPATH("data", "corpus"), LPATH("data", "corpus2"),
               LPATH("data", "corpus3"), LPATH("data", "corpus4"),
               LPATH("data", "corpus5")]
META = LPATH("data", "word_vectors_meta.json")
VECP = LPATH("data", "word_vectors.npy")
OUT_W = LPATH("data", "weight_functions.npz")

CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 300000
MAX_TOK = int(sys.argv[2]) if len(sys.argv) > 2 else 300000
LAM = 1.0
ALL_NAMES = PHRASE_NAMES + LOGIC_NAMES
K = len(ALL_NAMES)
PHRASE_DIR = {"主谓": "child", "动宾": "head", "定中": "child", "状中": "child",
              "动补": "head", "联合": "child", "同位": "child", "连动": "head"}
SKIP_POS = {"AUX", "PART", "DET", "ADP", "CCONJ", "SCONJ", "PRON", "PUNCT", "SYM", "X"}

vm = json.load(open(META, encoding="utf-8"))
WORDS = {w: i for i, w in enumerate(vm["words"])}
FREQ = dict(zip(vm["words"], vm["freqs"]))
VEC = np.load(VECP)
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


def vec_of(t):
    k = t.lemma_.lower()
    if k in WORDS:
        return VEC[WORDS[k]]
    v = np.zeros(37, dtype=np.float32)
    pm = {"NOUN": 0, "PROPN": 0, "VERB": 1, "ADJ": 2, "ADV": 3, "ADP": 4,
          "CCONJ": 4, "SCONJ": 4, "NUM": 5, "DET": 5, "PRON": 6}
    v[18 + pm.get(t.pos_, 7)] = 1 / 3
    v[26] = 1 / 3
    return v / max(v.sum(), 1e-9)


def depth_of(t, cap=10):
    d = 0
    while t.head is not t and d < cap:
        t = t.head; d += 1
    return d


X, Y = [], []
t0 = time.time()
n_doc = 0
for doc in nlp.pipe(chunks, batch_size=2):
    n_doc += 1
    toks = [t for t in doc if t.is_alpha and t.lemma_.strip()]
    N = len(toks)
    if N < 3:
        continue
    # ---- 抽边（与 build_svd 同口径）----
    deg = [dict() for _ in range(K)]
    spans = split_clauses(doc)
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

    for t in doc:
        if not t.is_alpha or t.head is t or t.pos_ in SKIP_POS or t.head.pos_ in SKIP_POS:
            continue
        name = DEP2PHRASE.get(t.dep_)
        if not name:
            continue
        k = PHRASE_NAMES.index(name)
        a, b = (t, t.head) if PHRASE_DIR[name] == "child" else (t.head, t)
        deg[k][a.i] = deg[k].get(a.i, 0) + 1
        deg[k][b.i] = deg[k].get(b.i, 0) + 1

    for c in range(len(spans) - 1):
        for name, w in (connective_of(doc, spans[c]) + connective_of(doc, spans[c + 1])):
            if name not in LOGIC_NAMES:
                continue
            k = len(PHRASE_NAMES) + LOGIC_NAMES.index(name)
            h1, h2 = heads[c], heads[c + 1]
            deg[k][h1] = deg[k].get(h1, 0) + 1
            deg[k][h2] = deg[k].get(h2, 0) + 1

    # ---- 每句归一成"份额" ----
    Ys = np.zeros((N, K), dtype=np.float32)
    idx_map = {t.i: j for j, t in enumerate(toks)}
    for k in range(K):
        d = deg[k]
        s = sum(v for i, v in d.items() if i in idx_map)
        if s <= 0:
            continue
        for i, v in d.items():
            if i in idx_map:
                Ys[idx_map[i], k] = v / s

    # ---- 特征 ----
    for j, t in enumerate(toks):
        v = vec_of(t)
        f = np.empty(48, dtype=np.float32)
        f[:37] = v
        f[37] = j / N
        f[38] = (N - j) / N
        f[39] = 1.0 if j == 0 else 0.0
        f[40] = 1.0 if j == N - 1 else 0.0
        f[41] = math.log1p(FREQ.get(t.lemma_.lower(), 0)) / 12.0
        f[42] = 1.0 if t.pos_ in SKIP_POS else 0.0
        f[43] = math.log1p(len(list(t.children))) / 2.0
        f[44] = depth_of(t) / 10.0
        f[45] = 1.0 if t.pos_ == "VERB" else 0.0
        f[46] = 1.0 if t.pos_ in ("NOUN", "PROPN") else 0.0
        f[47] = 1.0 if t.i in [h for h in heads] else 0.0
        X.append(f); Y.append(Ys[j])

    if n_doc % 10 == 0:
        print("  块 %d/%d | token %d | %.0fs" % (n_doc, len(chunks), len(X), time.time() - t0), flush=True)
    if len(X) >= MAX_TOK:
        break

X = np.asarray(X, dtype=np.float64)
Y = np.asarray(Y, dtype=np.float64)
print("样本 %d × 特征 %d | 标签 %d 类" % (X.shape[0], X.shape[1], Y.shape[1]), flush=True)

# ---- 划分训练/测试 ----
rng = np.random.default_rng(42)
perm = rng.permutation(len(X))
cut = int(len(X) * 0.8)
tr, te = perm[:cut], perm[cut:]

# ---- Ridge 闭式解 ----
Xtr, Ytr = X[tr], Y[tr]
mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-6
Xs = (Xtr - mu) / sd
W = np.linalg.solve(Xs.T @ Xs + LAM * np.eye(X.shape[1]), Xs.T @ Ytr)
b = Ytr.mean(0) - ((mu / sd) @ W)

# ---- 评估 ----
Xte = (X[te] - mu) / sd
P = Xte @ W + b
Yte = Y[te]


def spearman(a, b_):
    if a.std() < 1e-9 or b_.std() < 1e-9:
        return float("nan")
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b_))
    return float(np.corrcoef(ra, rb)[0, 1])


print("\n=== 24 个权重函数拟合结果（测试集）===")
print("  %-6s %8s %8s %10s" % ("关系", "R²", "Spearman", "正样本占比"))
ok = []
for k, name in enumerate(ALL_NAMES):
    yt, yp = Yte[:, k], P[:, k]
    ss_res = ((yt - yp) ** 2).sum()
    ss_tot = ((yt - yt.mean()) ** 2).sum()
    r2 = 1 - ss_res / (ss_tot + 1e-12)
    sp = spearman(yt, yp)
    pos = float((yt > 0).mean())
    ok.append((name, r2, sp, pos))
    print("  %-6s %8.3f %8.3f %9.1f%%" % (name, r2, sp, pos * 100))

usable = [o for o in ok if o[3] > 0.01]
print("\n可用（正样本 > 1%%）：%d 个 | 平均 R² %.3f | 平均 Spearman %.3f" % (
    len(usable), np.mean([o[1] for o in usable]), np.mean([o[2] for o in usable])))

np.savez_compressed(OUT_W, W=W.astype(np.float32), b=b.astype(np.float32),
                    mu=mu.astype(np.float32), sd=sd.astype(np.float32),
                    relations=np.array(ALL_NAMES))
print("保存 %s (%.1f KB)" % (OUT_W, os.path.getsize(OUT_W) / 1024))
