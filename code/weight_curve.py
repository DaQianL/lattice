# -*- coding: utf-8 -*-
"""
一句话 → 每个词的【3 维】权重 → 关于位置的连续函数表达式。

一、多维权重从哪来（修正版）
    w_k(i) = Σ_{j≠i} max(0, f_k(v_i, v_j))     k = 因果 / 目的 / 承接
    即：第 i 个词与句中所有其他词的关系强度，按类池化。
    这与词库级 word_weights_v4 完全同口径，区别只是池化范围从全词表缩到本句。
    （旧版用 TextRank 标量乘 α，三类形状必然相同，不是真多维，已废弃）

二、函数形式
    基函数（重叠高斯核，端点也覆盖）：
        φ_0(t) = 1
        φ_m(t) = exp( -(t - μ_m)^2 / (2σ^2) ),  μ_m = (m-0.5)/M,  m=1..M
    表达式：
        w_k(t) = c_k0 + Σ_m c_km · φ_m(t),   t = i/(n-1) ∈ [0,1]
    系数由线性最小二乘闭式求解。

用法：
    python weight_curve.py "She ate a lot, so she felt sick."
    python weight_curve.py --demo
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
import numpy as np, sys, json

sys.path.insert(0, CODE_DIR)
from analyze_sentence_mlp import (nlp, token_vec, mlp_scores, LOGIC, FUNC_WORDS)

M_MAX = 6


def sent_multi_weights(sent):
    """返回 (tokens, Wk(n,3), S(n,n,3))"""
    doc = nlp(sent)
    toks = [t for t in doc if t.is_alpha and not t.is_space]
    n = len(toks)
    if n == 0:
        return None, None, None
    V = np.array([token_vec(t)[0] for t in toks], dtype=np.float32)
    S = np.zeros((n, n, 3), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if i != j:
                S[i, j] = mlp_scores(V[i], V[j])[:3]
    Wk = np.maximum(S, 0.0).sum(1).astype(np.float64)   # (n,3)
    # 功能词降权 ×0.2（与 analyze 的 TextRank 口径一致），否则 a/the 这类词
    # 会因与所有词都有弱关系而池化出虚高权重
    for i, tk in enumerate(toks):
        if tk.lemma_.lower() in FUNC_WORDS:
            Wk[i] *= 0.2
    return toks, Wk, S


def make_basis(t, M, sigma=None):
    """重叠高斯基，端点也覆盖。返回 Phi(n, M+1), mu(M,), sigma"""
    n = len(t)
    mu = (np.arange(M) + 0.5) / M
    if sigma is None:
        sigma = 0.7 / M
    Phi = np.exp(-((t[:, None] - mu[None, :]) ** 2) / (2 * sigma ** 2))
    return np.concatenate([np.ones((n, 1)), Phi], axis=1), mu, sigma


def fit(t, y, M):
    n = len(t)
    M = int(min(M, max(2, n - 1)))          # 基个数上限放宽到 n-1
    Phi, mu, sigma = make_basis(t, M)
    c, *_ = np.linalg.lstsq(Phi, y, rcond=None)
    yh = Phi @ c
    ss_res = float(((y - yh) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum()) + 1e-12
    return c, mu, sigma, 1.0 - ss_res / ss_tot, yh, M


def expr(name, c, mu, sigma):
    parts = ["%.4f" % c[0]]
    for m in range(len(mu)):
        v = c[m + 1]
        if abs(v) < 1e-4:
            continue
        parts.append("%s %.4f·G(t;%.3f)" % ("+" if v > 0 else "-", abs(v), mu[m]))
    head = "%s(t) = " % name
    lines, cur = [], head
    for p in parts:
        if len(cur) + len(p) > 94:
            lines.append(cur)
            cur = "        "
        cur += p + " "
    lines.append(cur)
    return "\n".join(lines)


def curve_of(sent, verbose=True):
    toks, Wk, S = sent_multi_weights(sent)
    if toks is None:
        return None
    n = len(toks)
    t = np.linspace(0.0, 1.0, n) if n > 1 else np.array([0.5])
    res = {"sent": sent, "tokens": [x.text for x in toks], "n": n,
           "t": t.tolist(), "W": Wk.tolist(), "curves": {}}

    if verbose:
        print("=" * 80)
        print("句：", sent)
        print("n = %d 词    t_i = i/(n-1)" % n)
        print("-" * 80)
        print("%-4s %-13s %9s %9s %9s" % ("i", "词", "因果", "目的", "承接"))
        for i in range(n):
            print("%-4d %-13s %9.3f %9.3f %9.3f" % (
                i, toks[i].text, Wk[i, 0], Wk[i, 1], Wk[i, 2]))
        print("-" * 80)
        print("【位置-权重 函数表达式】（重叠高斯基，σ=0.7/M）")

    for k, name in enumerate(LOGIC):
        c, mu, sigma, r2, yh, M = fit(t, Wk[:, k], M_MAX)
        res["curves"][name] = {"c": c.tolist(), "mu": mu.tolist(), "sigma": sigma,
                               "M": M, "r2": r2, "y_hat": yh.tolist()}
        if verbose:
            print("\n" + expr("w_%s" % name, c, mu, sigma))
            print("        M=%d  R²=%.4f" % (M, r2))

    tot = Wk.sum(1)
    c, mu, sigma, r2, yh, M = fit(t, tot, M_MAX)
    res["total"] = {"c": c.tolist(), "mu": mu.tolist(), "sigma": sigma,
                    "M": M, "r2": r2, "y_hat": yh.tolist()}
    if verbose:
        print("\n" + expr("w_total", c, mu, sigma))
        print("        M=%d  R²=%.4f" % (M, r2))
        print("-" * 80)
    return res


DEMO = [
    "She ate a lot, so she felt sick.",
    "Because the road was closed, the bus was delayed.",
    "Although it was raining, we went out.",
    "The company fired him, so he sued them.",
]

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--demo":
        for s in DEMO:
            curve_of(s)
            print()
    elif len(sys.argv) > 1:
        curve_of(" ".join(sys.argv[1:]))
    else:
        curve_of(DEMO[0])
