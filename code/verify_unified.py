# -*- coding: utf-8 -*-
"""验证统一形式：
1) 用 75 维关系函数算梯度权重 w_i,k = Σ_j f_k(i,j)（池化），看排序像不像人话
2) 验 f_k(i,j) = (∂w_i,k/∂v_j) · v_j 是否在数值上成立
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
import numpy as np, json, spacy, os, random

BASE = ROOT
z = np.load(os.path.join(BASE,"data","relfn_75_pred.npz"))
U, Vm, bc = z["U"], z["V"], z["b"]
Wp, bp, PC8, Xm, Xs = z["Wp"], z["bp"], z["PC8"], z["Xm"], z["Xs"]
meta = json.load(open(os.path.join(BASE,"data","word_vectors_meta.json"),encoding="utf-8"))
arr = np.load(os.path.join(BASE,"data","word_vectors.npy")).astype(np.float32)
SEM = np.load(os.path.join(BASE,"data","kg_sem_vec.npy")).astype(np.float32)
WORDS = meta["words"]; W = {w:i for i,w in enumerate(WORDS)}
RELS = ["因果","目的","承接","无关系"]

# 重建 75 维向量（与训练脚本一致）
sem8 = SEM @ PC8
sem8 = sem8/(np.linalg.norm(sem8,axis=1,keepdims=True)+1e-8)
BASE45 = np.concatenate([arr,sem8],axis=1).astype(np.float32)
prof = np.clip(((BASE45-Xm)/Xs)@Wp+bp,0,None).astype(np.float32)
Vec = np.concatenate([BASE45,prof],axis=1).astype(np.float32)
d = Vec.shape[1]

def f(k, i, j):
    return float((U[k].T@Vec[i]) @ (Vm[k].T@Vec[j]) + bc[k])

nlp = spacy.load("en_core_web_md")
SENTS = [
 "She ate a lot, so she felt sick.",
 "He was tired because the work was hard.",
 "The rain cancelled the game because the field was flooded.",
 "It rained. We stayed home.",
 "The government announced a new tax policy yesterday.",
]
print("="*80)
print("【第2步】梯度/池化权重：w_i,k = Σ_{j≠i} f_k(i,j)")
for s in SENTS:
    doc = nlp(s)
    toks = [t for t in doc if t.is_alpha]
    idx = [W[t.lemma_.lower()] for t in toks if t.lemma_.lower() in W]
    if len(idx) != len(toks):
        toks = [t for i,t in enumerate(toks) if t.lemma_.lower() in W]
        idx = [W[t.lemma_.lower()] for t in toks]
    n = len(idx)
    if n < 2: continue
    V = Vec[idx]
    # 每类的池化权重
    w = np.zeros((n,3),dtype=np.float32)
    for k in range(3):
        for a in range(n):
            for b in range(n):
                if a!=b:
                    val = f(k,idx[a],idx[b])
                    if val > 0: w[a,k] += val
    # 归一化到句内占比
    total = w.sum()
    wp = w/total if total>0 else w
    wn = wp.sum(1)
    order = np.argsort(-wn)
    print("\n%s" % s)
    for p in order[:4]:
        ks = np.argsort(-w[p])[:2]
        kd = " ".join("%s %.2f"%(RELS[k],w[p,k]) for k in ks if w[p,k]>0)
        print("   %-12s 权重 %.3f | %s" % (toks[p].text, wn[p], kd))

print("\n"+"="*80)
print("【第3步】验 f_k(i,j) == (∂w_i,k/∂v_j)·v_j + bias")
# 池化 w_i,k = Σ_{l≠i} v_iᵀ A_k v_l
# 对 v_j (j≠i) 求偏导 = v_iᵀ A_k  →  点乘 v_j = v_iᵀ A_k v_j = f_k(i,j)
# 注意：训练时 A_k = U_k Vm_kᵀ，所以 v_iᵀ A_k = (Vm_k @ v_i)ᵀ @ U_kᵀ ... 需按实际分解推导
# 实际 f = v_iᵀ U_k Vm_kᵀ v_j = (U_kᵀ v_i) · (Vm_kᵀ v_j)
# 对 v_j 求偏导 = U_kᵀ v_i ... 通过 Vm_k 传递
rng = random.Random(7)
pairs = []
allw = list(W.keys())
for _ in range(200):
    a,b = rng.sample(allw,2)
    if a in W and b in W: pairs.append((W[a],W[b]))

errs = {k:[] for k in range(3)}
for i,j in pairs:
    Vj = Vec[j]
    for k in range(3):
        # f = (Uᵀ v_i) · (Vmᵀ v_j)
        # ∂f/∂v_j = Vm_k (U_kᵀ v_i)  ← 链式法则
        grad = Vm[k] @ (U[k].T @ Vec[i])
        recon = float(grad @ Vj) + float(bc[k])
        true = f(k,i,j)
        errs[k].append(abs(recon-true))

for k in range(3):
    e=np.array(errs[k])
    print("  %-4s 最大误差 %.2e | 平均 %.2e | 是否成立 %s" %
          (RELS[k],e.max(),e.mean(),"✅" if e.max()<1e-3 else "❌"))
