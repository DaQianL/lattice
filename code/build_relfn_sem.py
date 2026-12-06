# -*- coding: utf-8 -*-
"""对照实验：用【语义向量】而不是 37 维角色向量做输入。
特征 = [s_i ; s_j ; s_i⊙s_j ; |s_i−s_j|]，s 来自 spaCy 300 维语义向量。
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
import os, json, glob, random, sys
import numpy as np
import spacy

META = LPATH("data", "word_vectors_meta.json")
KG = LPATH("data", "_kg")
OUT = LPATH("data", "rel_functions_sem.npz")
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 40000

CN_MAP = {"/r/Causes": "因果", "/r/CausesDesire": "因果", "/r/Entails": "因果",
          "/r/HasPrerequisite": "条件", "/r/UsedFor": "目的",
          "/r/MotivatedByGoal": "目的", "/r/HasSubEvent": "承接"}
AT_MAP = {"xEffect": "因果", "Causes": "因果", "xIntent": "目的", "HasSubEvent": "承接"}

vm = json.load(open(META, encoding="utf-8"))
WORDS = {w: i for i, w in enumerate(vm["words"])}
STOP = {"a", "an", "the", "be", "is", "are", "was", "were", "have", "has", "had",
        "do", "does", "did", "person", "personx", "persony", "someone", "something",
        "it", "this", "that", "there", "to", "of", "and", "or", "in", "on", "at"}


def norm(w):
    w = str(w).lower().strip(".,!?;:\"'()")
    if w in WORDS: return w
    for suf, rep in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"),
                     ("ing", ""), ("ing", "e"), ("d", "")):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            c = w[:-len(suf)] + rep
            if c in WORDS: return c
    return None


def head(txt):
    if not txt: return None
    s = str(txt)
    if s.startswith("/c/"):
        p = s.split("/")
        if len(p) > 3: s = p[3]
    for raw in s.replace("_", " ").split():
        w = norm(raw)
        if w and w not in STOP:
            return w
    return None


pairs = {}
for k, v in json.load(open(LPATH("data", "kg_pairs.json"), encoding="utf-8")).items():
    pairs[k] = set(tuple(x) for x in v)

RELS = [k for k in ("因果", "目的", "承接", "条件") if len(pairs.get(k, [])) >= 300]
print("关系:", {k: len(pairs[k]) for k in RELS}, flush=True)
RI = {r: i for i, r in enumerate(RELS)}

nlp = spacy.load("en_core_web_md")
allw = sorted({w for r in RELS for p in pairs[r] for w in p})
print("涉及词 %d，取语义向量..." % len(allw), flush=True)
SV = {}
for doc in nlp.pipe(allw, batch_size=256):
    if doc.has_vector and doc.vector_norm > 0:
        SV[doc.text] = doc.vector / (doc.vector_norm + 1e-9)
print("拿到语义向量 %d / %d" % (len(SV), len(allw)), flush=True)
allw = [w for w in allw if w in SV]

rng = random.Random(42)
hold = set(rng.sample(allw, max(1, int(len(allw) * 0.2))))


def feats(a, b):
    va, vb = SV[a], SV[b]
    return np.concatenate([va, vb, va * vb, np.abs(va - vb)]).astype(np.float32)


X, y, grp = [], [], []
for r in RELS:
    lst = [(a, b) for (a, b) in pairs[r] if a in SV and b in SV]
    if len(lst) > CAP:
        lst = rng.sample(lst, CAP)
    for (a, b) in lst:
        X.append(feats(a, b)); y.append(RI[r]); grp.append(a in hold or b in hold)
n_pos = len(X)
neg = 0
while neg < n_pos:
    a = allw[rng.randrange(len(allw))]; b = allw[rng.randrange(len(allw))]
    if a == b: continue
    if any((a, b) in pairs[r] for r in RELS): continue
    X.append(feats(a, b)); y.append(len(RELS)); grp.append(a in hold or b in hold)
    neg += 1

X = np.asarray(X); y = np.asarray(y); grp = np.asarray(grp)
print("样本 %d（正 %d 负 %d）| 特征 %d" % (len(X), n_pos, neg, X.shape[1]), flush=True)

tr = ~grp
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
Xs = ((X - mu) / sd).astype(np.float32)
nC = len(RELS) + 1
W = np.zeros((Xs.shape[1], nC), dtype=np.float32); b = np.zeros(nC, dtype=np.float32)
Y1 = np.eye(nC, dtype=np.float32)[y]
Xt, Yt, yt = Xs[tr], Y1[tr], y[tr]
lr, L2 = 0.5, 1e-3
for it in range(600):
    z = Xt @ W + b
    z -= z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    g = (p - Yt) / len(Xt)
    W -= lr * (Xt.T @ g + L2 * W); b -= lr * g.sum(0)
    if it % 100 == 0:
        loss = -np.log(np.clip(p[np.arange(len(Xt)), yt], 1e-9, 1)).mean()
        acc = float((z.argmax(1) == yt).mean())
        print("  iter %4d loss %.4f acc %.3f" % (it, loss, acc), flush=True)

print("\n=== 结果（语义向量版）===")
for tag, mask in (("训练集", tr), ("留出词", ~tr)):
    if mask.sum() == 0: continue
    pr = (Xs[mask] @ W + b).argmax(1)
    print("  %s 准确率 %.3f（%d 样本）" % (tag, float((pr == y[mask]).mean()), int(mask.sum())))
    for i, name in enumerate(RELS + ["无关系"]):
        m = mask & (y == i)
        if m.sum() == 0: continue
        pr2 = (Xs[m] @ W + b).argmax(1)
        print("     %-4s 样本 %6d 判对 %.2f" % (name, int(m.sum()), float((pr2 == y[m]).mean())))

np.savez_compressed(OUT, W=W, b=b, mu=mu, sd=sd, relations=np.array(RELS + ["无关系"]))
print("保存", OUT)
