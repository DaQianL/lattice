# -*- coding: utf-8 -*-
"""用现成知识库（ConceptNet + ATOMIC）建因果图，再跑 SVD。
比从语料抽边长三个数量级，解决"词对太稀疏、SVD 只能死记"的问题。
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
import os, sys, json, glob, math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds
import pyarrow.parquet as pq

META = LPATH("data", "word_vectors_meta.json")
KG = LPATH("data", "_kg")
OUT = LPATH("data", "word_svd_kg.npz")
OUT_META = LPATH("data", "word_svd_kg_meta.json")
D = int(sys.argv[1]) if len(sys.argv) > 1 else 16

# ConceptNet 关系 → 我们的类型（'inv' 表示方向要反过来）
CN_MAP = {
    "/r/Causes": ("因果", False),
    "/r/CausesDesire": ("因果", False),
    "/r/MotivatedByGoal": ("因果", False),
    "/r/Entails": ("因果", False),
    "/r/HasPrerequisite": ("条件", True),      # X 需要 Y → Y 是条件
    "/r/UsedFor": ("目的", False),
    "/r/HasSubEvent": ("承接", False),
}
# ATOMIC 关系 → 类型
AT_MAP = {
    "xEffect": ("因果", False),
    "Causes": ("因果", False),
    "xIntent": ("目的", False),
    "HasSubEvent": ("承接", False),
}
STOP = {"a", "an", "the", "be", "is", "are", "was", "were", "have", "has", "had",
        "do", "does", "did", "person", "personx", "persony", "someone", "something",
        "it", "this", "that", "there", "to", "of", "and", "or", "in", "on", "at"}

vm = json.load(open(META, encoding="utf-8"))
WORDS = {w: i for i, w in enumerate(vm["words"])}
V = len(WORDS)


def norm(w):
    """轻量还原：abandons → abandon；used → use；running → run"""
    w = w.lower().strip(".,!?;:\"'()")
    if w in WORDS:
        return w
    for suf, rep in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"),
                     ("ing", ""), ("ing", "e"), ("d", "")):
        if w.endswith(suf) and len(w) > len(suf) + 2:
            c = w[:-len(suf)] + rep
            if c in WORDS:
                return c
    return None


def head(txt):
    if not txt:
        return None
    s = str(txt)
    if s.startswith("/c/"):
        parts = s.split("/")
        if len(parts) > 3:
            s = parts[3]
    for raw in s.replace("_", " ").split():
        w = norm(raw)
        if w and w not in STOP:
            return w
    return None


def collect():
    """返回 {(rel, w1, w2): weight}"""
    out = {}
    # ---- ConceptNet ----
    for f in sorted(glob.glob(os.path.join(KG, "cn*.parquet"))):
        t = pq.read_table(f, columns=["rel", "arg1", "arg2", "weight", "lang"])
        rows = t.to_pylist()
        hit = 0
        for r in rows:
            if r.get("lang") not in ("en", None):
                continue
            mp = CN_MAP.get(r["rel"])
            if not mp:
                continue
            name, inv = mp
            a, b = head(r["arg1"]), head(r["arg2"])
            if not a or not b or a == b:
                continue
            if inv:
                a, b = b, a
            try:
                wt = float(r.get("weight") or 1.0)
            except Exception:
                wt = 1.0
            key = (name, a, b)
            out[key] = out.get(key, 0.0) + max(wt, 0.1)
            hit += 1
        print("  %-12s %7d 行 | 命中 %5d" % (os.path.basename(f), len(rows), hit), flush=True)

    # ---- ATOMIC ----
    for f in glob.glob(os.path.join(KG, "atomic*.parquet")):
        t = pq.read_table(f, columns=["event", "relation", "tail"])
        hit = 0
        for r in t.to_pylist():
            mp = AT_MAP.get(r["relation"])
            if not mp:
                continue
            name, _inv = mp
            a = head(r["event"])
            if not a:
                continue
            tails = r["tail"]
            if isinstance(tails, str):
                try:
                    tails = json.loads(tails.replace("'", '"'))
                except Exception:
                    tails = [tails]
            for tb in (tails or []):
                b = head(tb)
                if b and b != a:
                    out[(name, a, b)] = out.get((name, a, b), 0.0) + 1.0
                    hit += 1
        print("  %-12s 命中 %5d" % (os.path.basename(f), hit), flush=True)
    return out


print("收集边 ...", flush=True)
edges = collect()
print("总边数 %d | 类型分布 %s" % (
    len(edges), {n: sum(1 for (k, _, _) in edges if k == n) for n in ("因果", "条件", "目的", "承接")}), flush=True)

# ---- 每个类型单独分解 ----
Us, Vs, SUP = {}, {}, np.zeros((V, 4), dtype=np.int32)
NAMES = ["因果", "条件", "目的", "承接"]
for ki, name in enumerate(NAMES):
    sub = {(a, b): w for (k, a, b), w in edges.items() if k == name}
    if len(sub) < 200:
        print("  %-4s 边太少 %d 跳过" % (name, len(sub)), flush=True)
        continue
    nodes = sorted({WORDS[x] for pair in sub for x in pair})
    idx = {n: i for i, n in enumerate(nodes)}
    tot = sum(sub.values())
    outw, inw = {}, {}
    for (a, b), w in sub.items():
        ia, ib = WORDS[a], WORDS[b]
        outw[ia] = outw.get(ia, 0) + w
        inw[ib] = inw.get(ib, 0) + w
    rr, cc, vv = [], [], []
    for (a, b), w in sub.items():
        ia, ib = WORDS[a], WORDS[b]
        pmi = math.log((w * tot) / (outw[ia] * inw[ib] + 1e-9) + 1e-9)
        rr.append(idx[ia]); cc.append(idx[ib]); vv.append(max(pmi, 0.0) * math.sqrt(w))
    n = len(nodes)
    A = coo_matrix((vv, (rr, cc)), shape=(n, n)).tocsr()
    kk = min(D, n - 1)
    try:
        u, s, vt = svds(A, k=kk, which="LM")
    except Exception as e:
        print("  %-4s SVD 失败 %s" % (name, str(e)[:40]), flush=True); continue
    o = np.argsort(-s)
    u, s, vt = u[:, o], s[o], vt[o, :]
    sq = np.sqrt(np.maximum(s, 0))
    Uf = np.zeros((V, kk), dtype=np.float32); Vf = np.zeros((V, kk), dtype=np.float32)
    for nd, i in idx.items():
        Uf[nd] = (u[i] * sq).astype(np.float32)
        Vf[nd] = (vt[:, i] * sq).astype(np.float32)
    Us[name], Vs[name] = Uf, Vf
    taken = np.abs(Uf).sum(1) > 0
    SUP[taken, ki] = 1
    print("  %-4s 节点 %5d 边 %6d 有效词 %5d | 解释度 %.2f" % (
        name, n, len(sub), int(taken.sum()),
        float((s ** 2).sum() / (A.multiply(A).sum() + 1e-9))), flush=True)

np.savez_compressed(OUT, **Us, **{("V__" + k): v for k, v in Vs.items()})
json.dump({"relations": list(Us), "d": D, "source": "conceptnet+atomic"},
          open(OUT_META, "w", encoding="utf-8"), ensure_ascii=False)
print("保存 %s (%.1f MB)" % (OUT, os.path.getsize(OUT) / 1048576))
