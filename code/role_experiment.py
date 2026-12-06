# -*- coding: utf-8 -*-
"""
角色矩阵 → 信息权重：五种设定的对比实验。

目标变量：analyze() 的 TextRank 权重（当前系统认可的权重，非金标准）

五种特征设定：
  P   位置        t = i/(n-1)                                   （基线）
  D   句法角色    M_dep (13) @ β                                手工/拟合
  S   语义角色    词向量前 18 维（施事/受事/工具…）
  DS  两者结合    [M_dep ; sem18] 拼接
  DSN 结合+新颖   [M_dep ; sem18 ; novelty]  novelty = -log(freq)·首现加权

评估：留出集 Spearman ρ（预测 vs 实测），以及拟合 β 的稳定性。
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
import numpy as np, glob, sys, random, json

sys.path.insert(0, CODE_DIR)
from analyze_sentence_mlp import nlp, analyze, WORDS, W as WIDX
from role_matrix import role_matrix, BETA, ROLES
from scipy.stats import spearmanr

BASE = ROOT
META = json.load(open(BASE + r"\data\word_vectors_meta.json", encoding="utf-8"))
FREQ = np.array(META["freqs"], dtype=np.float64)
LOGF = np.log(FREQ + 1.0)


def detok(tokens):
    s = " ".join(tokens)
    for p in [",", ".", "!", "?", ";", ":", ")", "]", "'s"]:
        s = s.replace(" " + p, p)
    s = s.replace("( ", "(").replace("[ ", "[")
    s = s.replace(" n't", "n't").replace(" '", "'")
    return s


def load_sents(n=260, lo=8, hi=24):
    out = []
    files = glob.glob(BASE + r"\data\corpus*\*.txt")
    for f in files:
        for line in open(f, encoding="utf-8", errors="ignore"):
            t = line.split()
            if lo <= len(t) <= hi and t and t[0].isalpha():
                out.append(detok(t))
            if len(out) >= n * 3:
                break
        if len(out) >= n * 3:
            break
    random.Random(11).shuffle(out)
    return out[:n]


def sem18(sent_toks):
    """词向量前 18 维（语义角色）"""
    from analyze_sentence_mlp import token_vec
    v = np.array([token_vec(t)[0][:18] for t in sent_toks], dtype=np.float32)
    return v


def novelty(sent_toks, lem):
    """新颖分：低频词高、重复出现低"""
    seen = {}
    nv = np.zeros(len(sent_toks), dtype=np.float32)
    for i, w in enumerate(lem):
        k = WIDX.get(w)
        idf = -LOGF[k] if k is not None else 0.0
        idf = idf / 10.0
        seen[w] = seen.get(w, 0) + 1
        nv[i] = idf * (1.0 if seen[w] == 1 else 0.25)
    return nv


def build_dataset(sents):
    rows = []
    for si, s in enumerate(sents):
        try:
            r = analyze(s, verbose=False)
            if r is None:
                continue
            toks, M, deps = role_matrix(s)
            if len(toks) != len(r["weights"]) or len(toks) < 4:
                continue
            lem = [t.lemma_.lower() for t in toks]
            rows.append({
                "i": si, "n": len(toks),
                "w": np.asarray(r["weights"], dtype=np.float64),
                "t": np.linspace(0, 1, len(toks)),
                "M": M,
                "S": sem18(toks),
                "N": novelty(toks, lem),
            })
        except Exception:
            continue
    return rows


def stack(rows, kind):
    Xs, ys = [], []
    for r in rows:
        if kind == "P":
            X = r["t"].reshape(-1, 1)
        elif kind == "D":
            X = r["M"]
        elif kind == "S":
            X = r["S"]
        elif kind == "DS":
            X = np.concatenate([r["M"], r["S"]], axis=1)
        elif kind == "DSN":
            X = np.concatenate([r["M"], r["S"], r["N"].reshape(-1, 1)], axis=1)
        Xs.append(X); ys.append(r["w"])
    return np.concatenate(Xs, 0), np.concatenate(ys, 0)


def ridge_fit(X, y, lam=1.0):
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d)
    return np.linalg.solve(A, X.T @ y)


def evaluate(train, test, kind, lam=1.0):
    Xtr, ytr = stack(train, kind)
    beta = ridge_fit(Xtr, ytr, lam)
    rhos = []
    for r in test:
        Xte = stack([r], kind)[0]
        pred = Xte @ beta
        if len(pred) > 2 and np.std(pred) > 1e-9:
            rhos.append(spearmanr(pred, r["w"]).statistic)
    return float(np.mean(rhos)) if rhos else float("nan"), beta


if __name__ == "__main__":
    N = 260
    print("加载语料句…", flush=True)
    sents = load_sents(N)
    print("候选 %d 句，开始分析（较慢）…" % len(sents), flush=True)
    rows = build_dataset(sents)
    print("有效 %d 句，共 %d 个词样本" % (len(rows), sum(r["n"] for r in rows)), flush=True)

    random.Random(2026).shuffle(rows)
    k = max(1, int(len(rows) * 0.2))
    test, train = rows[:k], rows[k:]
    print("训练 %d 句 / 留出 %d 句\n" % (len(train), len(test)))

    print("%-6s %-24s %8s" % ("代号", "特征", "留出 ρ"))
    print("-" * 46)
    res = {}
    for kind, label in [("P", "位置 t"),
                        ("D", "句法角色 13"),
                        ("S", "语义角色 18"),
                        ("DS", "句法+语义 31"),
                        ("DSN", "句法+语义+新颖 32")]:
        rho, beta = evaluate(train, test, kind)
        res[kind] = (rho, beta)
        print("%-6s %-24s %+8.3f" % (kind, label, rho))

    print("\n各特征单独的解释力（与留出实测的相关）：")
    for kind in ("P", "D", "S", "DS", "DSN"):
        print("  %-4s ρ = %+.3f" % (kind, res[kind][0]))

    # 句法角色的拟合 β（看哪些角色真的重要）
    bd = res["D"][1]
    print("\n拟合出的角色权重 β（按绝对值排序）：")
    order = np.argsort(-np.abs(bd))
    for i in order:
        print("  %-8s %+.4f" % (ROLES[i], bd[i]))

    # 结合版里句法 vs 语义的贡献占比
    bds = res["DS"][1]
    nd = 13
    mag_d = float(np.abs(bds[:nd]).sum())
    mag_s = float(np.abs(bds[nd:]).sum())
    print("\n结合版贡献占比：句法 %.1f%%  语义 %.1f%%" % (
        100 * mag_d / (mag_d + mag_s), 100 * mag_s / (mag_d + mag_s)))
