# -*- coding: utf-8 -*-
"""
v4：把「词库级权重库」的关系函数从双线性(75维, 0.6894) 换成 MLP(81维, 0.7311)，
与句子级分析 analyze_sentence_mlp.py 的口径完全统一。

公式保持 v3 不变：
    w(i,k) = Σ_j  max(0, ( f_k(v_i,v_j) - mu_k ) / sd_k )
其中 f_k 现在是 MLP 的 raw logit（第 k 类：因果/目的/承接）。

为什么不能像双线性那样一次矩阵乘：
    MLP 有 ReLU，非线性，无法分解成 (Uᵀv_i)·(Vmᵀv_j)。
但第一层可以拆：
    x = [v_i ; v_j]  (162)
    x @ W1 + b1 = (v_i @ W1[:81] + b1) + (v_j @ W1[81:])
预计算 A = Vec@W1[:81] + b1  (V,128)
       B = Vec@W1[81:]       (V,128)
则固定 i 时： z1 = relu(A[i] + B)  —— 一次广播即可得到对全部 j 的第一层输出。
之后 z1@W2 → relu → @W3 就是 (V,128)@(128,64) 一次乘法。
比暴力 39690² 次 162×128 快两个数量级。

mu/sd 用 8000 行采样估计（约 3.2 亿样本，标准误 ≈ sd/17800，足够）。
产物：word_weights_v4.npy / _norm.npy / .json（v1~v3 全部保留，不覆盖）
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
import numpy as np, json, os, time, sys

BASE = ROOT
t0 = time.time()

# ---------- 加载 MLP 关系函数（与句子分析同一个文件）----------
z = np.load(os.path.join(BASE, "data", "relfn_mlp_sentfeat.npz"))
W1, b1 = z["W1"].astype(np.float32), z["b1"].astype(np.float32)
W2, b2 = z["W2"].astype(np.float32), z["b2"].astype(np.float32)
W3, b3 = z["W3"].astype(np.float32), z["b3"].astype(np.float32)
Wp, bp, PC8, Xm, Xs = z["Wp"], z["bp"], z["PC8"], z["Xm"], z["Xs"]
print("关系函数 acc = %.4f" % float(z["acc"]), flush=True)

# ---------- 重建 81 维词向量（逐字照抄 analyze_sentence_mlp.py）----------
meta = json.load(open(os.path.join(BASE, "data", "word_vectors_meta.json"), encoding="utf-8"))
arr = np.load(os.path.join(BASE, "data", "word_vectors.npy")).astype(np.float32)
SEM = np.load(os.path.join(BASE, "data", "kg_sem_vec.npy")).astype(np.float32)
WORDS = meta["words"]; W = {w: i for i, w in enumerate(WORDS)}
RELS = ["因果", "目的", "承接"]

sem32 = SEM @ PC8
sem32 = sem32 / (np.linalg.norm(sem32, axis=1, keepdims=True) + 1e-8)
BASE69 = np.concatenate([arr, sem32], axis=1).astype(np.float32)
prof = np.clip(((BASE69 - Xm) / Xs) @ Wp + bp, 0, None).astype(np.float32)
SF = np.load(os.path.join(BASE, "data", "word_sent_feat.npy")).astype(np.float32)
Vec = np.concatenate([BASE69, prof, SF], axis=1).astype(np.float32)
V, D = Vec.shape
assert D == 81 and W1.shape[0] == 2 * D, (D, W1.shape)
print("词表 %d × %d 维" % (V, D), flush=True)

# ---------- 预计算两侧投影 ----------
A = (Vec @ W1[:D] + b1).astype(np.float32)   # (V,128) 左半 + bias
B = (Vec @ W1[D:]).astype(np.float32)        # (V,128) 右半
print("两侧投影就绪 %.0fs" % (time.time() - t0), flush=True)

def row_scores(i, chunk=4096):
    """返回 (V,4) 原始 logit：第 i 个词作为 head，对全部 j 打分"""
    out = np.empty((V, 4), dtype=np.float32)
    Bi = B
    for s in range(0, V, chunk):
        e = min(s + chunk, V)
        z1 = A[i][None, :] + Bi[s:e]
        np.maximum(z1, 0, out=z1)
        z2 = z1 @ W2 + b2
        np.maximum(z2, 0, out=z2)
        out[s:e] = z2 @ W3 + b3
    return out

# ---------- 第一遍：采样估计 mu/sd ----------
rng = np.random.default_rng(2026)
SAMP = 8000
samp_idx = rng.choice(V, size=min(SAMP, V), replace=False)
acc_sum = np.zeros(3, dtype=np.float64); acc_sq = np.zeros(3, dtype=np.float64)
cnt = 0
ts = time.time()
for n, i in enumerate(samp_idx):
    sc = row_scores(int(i))[:, :3].astype(np.float64)
    acc_sum += sc.sum(0); acc_sq += (sc ** 2).sum(0)
    cnt += sc.shape[0]
    if (n + 1) % 2000 == 0:
        print("  采样 %d/%d  %.0fs" % (n + 1, len(samp_idx), time.time() - ts), flush=True)
MU = acc_sum / cnt
SD = np.sqrt(np.maximum(acc_sq / cnt - MU ** 2, 1e-12))
print("mu =", np.round(MU, 3), " sd =", np.round(SD, 3), flush=True)

# ---------- 第二遍：全遍历累加正边 ----------
Wmat = np.zeros((V, 3), dtype=np.float32)
tp = time.time()
for i in range(V):
    sc = row_scores(i)[:, :3]
    sc = (sc - MU) / SD
    np.maximum(sc, 0, out=sc)
    sc[i] = 0.0                       # 排除自环
    Wmat[i] = sc.sum(0)
    if (i + 1) % 2000 == 0:
        el = time.time() - tp
        print("  %d/%d  %.0fs  剩余约 %.0f 分钟" % (
            i + 1, V, el, el / (i + 1) * (V - i - 1) / 60), flush=True)

Wsum = Wmat.sum(1, keepdims=True); Wsum[Wsum == 0] = 1
Wnorm = (Wmat / Wsum).astype(np.float32)
np.save(os.path.join(BASE, "data", "word_weights_v4.npy"), Wmat)
np.save(os.path.join(BASE, "data", "word_weights_v4_norm.npy"), Wnorm)

freqs = meta["freqs"]
order = np.argsort(-np.array(freqs))[:5000]
lookup = {WORDS[i]: {"freq": freqs[i],
                     "w": [round(float(x), 4) for x in Wmat[i]],
                     "p": [round(float(x), 4) for x in Wnorm[i]]} for i in order}
json.dump({"relations": RELS, "dim": 3, "normalize": "row_sum_of_3",
           "model": "relfn_mlp_sentfeat (81d, acc=%.4f)" % float(z["acc"]),
           "vectors": lookup},
          open(os.path.join(BASE, "data", "word_weights_v4.json"), "w", encoding="utf-8"),
          ensure_ascii=False)
print("\n权重库已存 v4 | 总耗时 %.0fs" % (time.time() - t0), flush=True)

# ---------- 与 v3 对比 ----------
try:
    v3 = np.load(os.path.join(BASE, "data", "word_weights_v3.npy"))
    idx = {w: i for i, w in enumerate(WORDS)}
    print("\n抽查（v4 原池化值 / 归一占比 / v3 归一占比）:")
    for w in ["he", "yesterday", "say", "money", "rain", "flood", "because",
              "government", "work", "sick", "dog", "book"]:
        if w not in idx: continue
        i = idx[w]
        print("  %-12s %s | %s | v3 %s" % (
            w, np.round(Wmat[i], 2), np.round(Wnorm[i], 2), np.round(v3[i] / (v3[i].sum() + 1e-8), 2)))
    # 排序一致性（高频词范围）
    top = order[:3000]
    agree = []
    for k in range(3):
        r4 = np.argsort(-Wmat[top, k]); r3 = np.argsort(-v3[top, k])
        # Spearman 近似：排名相关系数
        from numpy import corrcoef
        agree.append(float(corrcoef(r4, r3)[0, 1]))
    print("  与 v3 的排序相关（前3000高频词）:", np.round(agree, 3))
except Exception as e:
    print("对比跳过:", e)
