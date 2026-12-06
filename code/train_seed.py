# -*- coding: utf-8 -*-
"""
在自标种子集上训练，验证流程。

数据：seed_news_10.json（10 段说明文，删除测试规范，75 个重要词）
评估：留一段交叉验证（LOO）——每折拿 1 段当测试，其余 9 段训练

特征与 train_importance.py 一致（24 维手工特征），便于对比。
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
import json, os, sys
import numpy as np

sys.path.insert(0, CODE_DIR)
import spacy
from spacy.tokens import Doc
from role_matrix import DEP2ROLE, ROLES, RI
from scipy.stats import spearmanr

BASE = ROOT
D = os.path.join(BASE, "data", "wordimp")
SEED = os.path.join(D, "seed_news_10.json")
nlp = spacy.load("en_core_web_md")

META = json.load(open(os.path.join(BASE, "data", "word_vectors_meta.json"), encoding="utf-8"))
WIDX = {w: i for i, w in enumerate(META["words"])}
LOGF = np.log(np.array(META["freqs"], dtype=np.float64) + 1.0)
IDF = -(LOGF - LOGF.mean()) / (LOGF.std() + 1e-9)
POS_LIST = ["NOUN", "VERB", "ADJ", "ADV", "OTHER"]


def analyze_doc(tokens):
    orig = nlp.tokenizer
    nlp.tokenizer = lambda text: Doc(nlp.vocab, words=tokens)
    try:
        return nlp(" ".join(tokens))
    finally:
        nlp.tokenizer = orig


def featurize(tokens, y):
    doc = analyze_doc(tokens)
    n = len(doc)
    rows = []
    for i, t in enumerate(doc):
        m = np.zeros(len(ROLES), dtype=np.float32)
        m[RI[DEP2ROLE.get(t.dep_, "OTHER")]] = 1.0
        p = np.zeros(len(POS_LIST), dtype=np.float32)
        p[POS_LIST.index(t.pos_) if t.pos_ in POS_LIST else POS_LIST.index("OTHER")] = 1.0
        k = WIDX.get(t.lemma_.lower())
        sc = np.array([
            IDF[k] if k is not None else 1.5,
            1.0 if t.pos_ == "PROPN" else 0.0,
            1.0 if (t.pos_ == "NUM" or t.like_num) else 0.0,
            i / max(n - 1, 1),
            n / 100.0,
        ], dtype=np.float32)
        rows.append(np.concatenate([m, p, sc]))
    return np.array(rows), np.asarray(y, dtype=np.float64)


def load_seed():
    d = json.load(open(SEED, encoding="utf-8"))
    out = []
    for tid, item in d.items():
        tokens = item["tokens"]
        imp = set(item["important"])
        y = np.array([1.0 if i in imp else 0.0 for i in range(len(tokens))])
        out.append((tid, tokens, y))
    return out


def ridge(X, y, lam=5.0):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


if __name__ == "__main__":
    data = load_seed()
    print("段数 %d，总词数 %d，重要词 %d" % (
        len(data), sum(len(t) for _, t, _ in data),
        int(sum(y.sum() for _, _, y in data))))

    feats = [(tid, featurize(t, y)[0], y) for tid, t, y in data]
    mu = np.concatenate([f for _, f, _ in feats]).mean(0)
    sd = np.concatenate([f for _, f, _ in feats]).std(0) + 1e-6
    feats = [(tid, (f - mu) / sd, y) for tid, f, y in feats]

    print("\n留一段交叉验证（10 折）：")
    print("%-8s %6s %8s %8s" % ("测试段", "词数", "重要数", "ρ"))
    rhos = []
    for i, (tid, X, y) in enumerate(feats):
        tr = [j for j in range(len(feats)) if j != i]
        Xtr = np.concatenate([feats[j][1] for j in tr])
        ytr = np.concatenate([feats[j][2] for j in tr])
        beta = ridge(Xtr, ytr)
        pred = X @ beta
        rho = spearmanr(pred, y).statistic if np.std(pred) > 1e-9 else float("nan")
        rhos.append(rho)
        print("%-8s %6d %8d %+8.3f" % (tid, len(y), int(y.sum()), rho))

    valid = [r for r in rhos if not np.isnan(r)]
    print("-" * 34)
    print("平均 ρ = %+.3f   （原混杂数据基线 0.507）" % np.mean(valid))

    # 对照：直接用先验 β 不训练
    print("\n对照（不训练，只用角色先验）：")
    from role_matrix import BETA
    rr = []
    for tid, X, y in feats:
        role_part = X[:, :len(ROLES)] @ (BETA - BETA.mean())
        if np.std(role_part) > 1e-9:
            rr.append(spearmanr(role_part, y).statistic)
    print("  平均 ρ = %+.3f" % np.mean(rr))
