# -*- coding: utf-8 -*-
"""24 个连续关系函数（先用知识库能覆盖的 3 类因果/目的/承接打样）。
f_k(i,j) = softmax( θ_k · [v_i ; v_j ; v_i⊙v_j ; |v_i−v_j|] )
正负样本一半一半；留出 20% 的"整词"测泛化。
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
import os, sys, json, glob, math, random
import numpy as np
import pyarrow.parquet as pq

META = LPATH("data", "word_vectors_meta.json")
VECP = LPATH("data", "word_vectors.npy")
KG = LPATH("data", "_kg")
OUT = LPATH("data", "rel_functions.npz")

CN_MAP = {"/r/Causes": ("因果", False), "/r/CausesDesire": ("因果", False),
          "/r/Entails": ("因果", False), "/r/HasPrerequisite": ("条件", True),
          "/r/UsedFor": ("目的", False), "/r/MotivatedByGoal": ("目的", False),
          "/r/HasSubEvent": ("承接", False)}
AT_MAP = {"xEffect": ("因果", False), "Causes": ("因果", False),
          "xIntent": ("目的", False), "HasSubEvent": ("承接", False)}

vm = json.load(open(META, encoding="utf-8"))
WORDS = {w: i for i, w in enumerate(vm["words"])}
V = len(WORDS)
VEC = np.load(VECP).astype(np.float32)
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


print("收集正样本 ...", flush=True)
pairs = {}          # (rel) -> set of (i, j)
for f in sorted(glob.glob(os.path.join(KG, "cn*.parquet"))):
    t = pq.read_table(f, columns=["rel", "arg1", "arg2", "lang"])
    for r in t.to_pylist():
        if r["lang"] != "en": continue
        mp = CN_MAP.get(r["rel"])
        if not mp: continue
        a, b = head(r["arg1"]), head(r["arg2"])
        if a and b and a != b:
            if mp[1]: a, b = b, a
            pairs.setdefault(mp[0], set()).add((a, b))
for f in glob.glob(os.path.join(KG, "atomic*.parquet")):
    t = pq.read_table(f, columns=["event", "relation", "tail"])
    for r in t.to_pylist():
        mp = AT_MAP.get(r["relation"])
        if not mp: continue
        a = head(r["event"])
        if not a: continue
        tails = r["tail"]
        if isinstance(tails, str):
            try: tails = json.loads(tails.replace("'", '"'))
            except Exception: tails = [tails]
        for tb in (tails or []):
            b = head(tb)
            if b and b != a:
                pairs.setdefault(mp[0], set()).add((a, b))

RELS = [k for k, v in pairs.items() if len(v) >= 500]
print("关系与边数:", {k: len(pairs[k]) for k in RELS}, flush=True)
RI = {r: i for i, r in enumerate(RELS)}

# ---- 留出 20% 的整词 ----
rng = random.Random(42)
allw = sorted({w for r in RELS for p in pairs[r] for w in p})
hold = set(rng.sample(allw, max(1, int(len(allw) * 0.2))))
print("涉及词 %d，留出 %d" % (len(allw), len(hold)), flush=True)


def feats(a, b):
    va, vb = VEC[WORDS[a]], VEC[WORDS[b]]
    return np.concatenate([va, vb, va * vb, np.abs(va - vb)])


X, y, grp = [], [], []
for r in RELS:
    for (a, b) in pairs[r]:
        if a not in WORDS or b not in WORDS: continue
        X.append(feats(a, b)); y.append(RI[r]); grp.append(a in hold or b in hold)
n_pos = len(X)
# 负样本：随机词对（同规模）
neg = 0
while neg < n_pos:
    a = allw[rng.randrange(len(allw))]; b = allw[rng.randrange(len(allw))]
    if a == b: continue
    if any((a, b) in pairs[r] for r in RELS): continue
    X.append(feats(a, b)); y.append(len(RELS)); grp.append(a in hold or b in hold)
    neg += 1

X = np.asarray(X, dtype=np.float64); y = np.asarray(y); grp = np.asarray(grp)
print("样本 %d（正 %d / 负 %d）| 特征 %d | 类别 %d" % (len(X), n_pos, neg, X.shape[1], len(RELS) + 1), flush=True)

tr = ~grp
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
Xs = (X - mu) / sd
nC = len(RELS) + 1
W = np.zeros((Xs.shape[1], nC)); b = np.zeros(nC)
Y1 = np.eye(nC)[y]

# ---- softmax 回归，全批梯度下降 ----
lr, L2 = 0.5, 1e-3
Xt = Xs[tr]; Yt = Y1[tr]
for it in range(1500):
    z = Xt @ W + b
    z -= z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    g = (p - Yt) / len(Xt)
    W -= lr * (Xt.T @ g + L2 * W)
    b -= lr * g.sum(0)
    if it % 300 == 0:
        loss = -np.log(np.clip(p[np.arange(len(Xt)), y[tr]], 1e-9, 1)).mean()
        print("  iter %4d loss %.4f" % (it, loss), flush=True)


def acc(mask):
    z = Xs[mask] @ W + b
    pred = z.argmax(1)
    return float((pred == y[mask]).mean()), pred


a_tr, _ = acc(tr)
te = ~tr
if te.sum() > 0:
    a_te, pred_te = acc(te)
else:
    a_te = float("nan")
print("\n=== 结果 ===")
print("  训练集准确率 %.3f" % a_tr)
print("  留出词准确率 %.3f（%d 个样本）" % (a_te, int(te.sum())))

# 混淆：留出集上，各类判对多少
if te.sum() > 0:
    for i, name in enumerate(RELS + ["无关系"]):
        m = te & (y == i)
        if m.sum() == 0: continue
        _, pr = acc(m)
        print("    %-4s 样本 %5d 判对 %.2f" % (name, int(m.sum()), float((pr == y[m]).mean())))

np.savez_compressed(OUT, W=W.astype(np.float32), b=b.astype(np.float32),
                    mu=mu.astype(np.float32), sd=sd.astype(np.float32),
                    relations=np.array(RELS + ["无关系"]))
print("保存 %s (%.1f KB)" % (OUT, os.path.getsize(OUT) / 1024))
