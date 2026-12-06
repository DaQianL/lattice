# -*- coding: utf-8 -*-
"""
准备「结构偏置注意力」实验数据。

思路：不做完整 transformer，只做一个最小的注意力池化模型：
    前句词序列 → 注意力聚合 → 预测后句第一个词

对比两组：
    baseline：标准注意力（QK）
    +bias   ：注意力分数再加 λ·f_k(v_i, v_j)（词对关系强度）

如果 +bias 的困惑度更低，说明「显式语义关系约束注意力」有效。

产出 data/attn_bias.npz：
    vocab      词表（含 <unk> <pad>）
    R          关系矩阵 (V,V,3)，f_k 原始 logit
    X          前句词 id 序列 (N, L)
    Y          后句首词 id (N,)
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
import os, sys, re, random, collections
import numpy as np

sys.path.insert(0, CODE_DIR)
from analyze_sentence_mlp import nlp, token_vec, mlp_scores, Vec, WORDS, W

BASE = ROOT
SRC = os.path.join(BASE, "data", "corpus2", "1_wiki_big.txt")
OUT = os.path.join(BASE, "data", "attn_bias.npz")

VOCAB_SIZE = 1500
MAX_LEN = 24
N_PAIRS = 20000


def main():
    # ---------- 1. 读语料，切句 ----------
    lines = [l.strip() for l in open(SRC, encoding="utf-8", errors="ignore")]
    sents = []
    for l in lines:
        if not l or l.startswith("="):
            continue
        l = l.replace("@-@", "-")
        for s in re.split(r"(?<=[.!?])\s+", l):
            t = s.split()
            if 4 <= len(t) <= MAX_LEN and t and t[0][0].isupper() \
               and sum(c.isalpha() for c in s) / max(len(s), 1) > 0.7:
                sents.append([w for w in t if w.isalpha() or "'" in w])
    print("句子 %d" % len(sents), flush=True)

    # ---------- 2. 词表 ----------
    cnt = collections.Counter(w.lower() for s in sents for w in s)
    vocab = ["<pad>", "<unk>"] + [w for w, _ in cnt.most_common(VOCAB_SIZE - 2)]
    w2i = {w: i for i, w in enumerate(vocab)}
    print("词表 %d，覆盖 %.1f%% 词次" % (
        len(vocab), 100 * sum(c for _, c in cnt.most_common(VOCAB_SIZE - 2)) / sum(cnt.values())))

    # ---------- 3. 关系矩阵 ----------
    print("计算关系矩阵 %d×%d…" % (len(vocab), len(vocab)), flush=True)
    # 取每个词在 39690 词表里的向量；不在的用零
    V = len(vocab)
    E = np.zeros((V, Vec.shape[1]), dtype=np.float32)
    for i, w in enumerate(vocab):
        k = W.get(w)
        if k is not None:
            E[i] = Vec[k]
    # 批量算 f_k：拆第一层，逐行广播
    z = np.load(os.path.join(BASE, "data", "relfn_mlp_sentfeat.npz"))
    W1, b1 = z["W1"].astype(np.float32), z["b1"].astype(np.float32)
    W2, b2 = z["W2"].astype(np.float32), z["b2"].astype(np.float32)
    W3, b3 = z["W3"].astype(np.float32), z["b3"].astype(np.float32)
    D = E.shape[1]
    A = (E @ W1[:D] + b1).astype(np.float32)
    B = (E @ W1[D:]).astype(np.float32)
    R = np.zeros((V, V, 3), dtype=np.float16)
    for i in range(V):
        z1 = A[i][None, :] + B
        np.maximum(z1, 0, out=z1)
        z2 = z1 @ W2 + b2
        np.maximum(z2, 0, out=z2)
        R[i] = (z2 @ W3 + b3)[:, :3].astype(np.float16)
        if (i + 1) % 300 == 0:
            print("  %d/%d" % (i + 1, V), flush=True)

    # ---------- 4. 句对 ----------
    pairs = []
    for i in range(len(sents) - 1):
        a, b = sents[i], sents[i + 1]
        if len(a) < 3 or not b:
            continue
        head = w2i.get(b[0].lower(), 1)
        if head == 1:          # 后句首词不在词表，跳过
            continue
        ids = [w2i.get(w.lower(), 1) for w in a][:MAX_LEN]
        pairs.append((ids, head))
    random.Random(2026).shuffle(pairs)
    pairs = pairs[:N_PAIRS]
    print("有效句对 %d" % len(pairs), flush=True)

    X = np.zeros((len(pairs), MAX_LEN), dtype=np.int32)
    M = np.zeros((len(pairs), MAX_LEN), dtype=np.float32)
    Y = np.zeros(len(pairs), dtype=np.int32)
    for i, (ids, h) in enumerate(pairs):
        X[i, :len(ids)] = ids
        M[i, :len(ids)] = 1.0
        Y[i] = h

    np.savez_compressed(OUT, vocab=np.array(vocab), R=R, X=X, M=M, Y=Y)
    print("\n已存 %s" % OUT)
    print("X %s  Y %s  R %s" % (X.shape, Y.shape, R.shape))


if __name__ == "__main__":
    main()
