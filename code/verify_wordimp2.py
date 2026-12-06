# -*- coding: utf-8 -*-
"""
在真人标注上试：成分 + 词频，能否把 0.388 推高？

特征：
  M    句法角色 13 维（one-hot）
  IDF  词频倒数（-log freq，标准化）—— 低频词信息量大
  POS  词性 5 类 one-hot（NOUN/VERB/ADJ/ADV/其他）

五种设定：
  E1  M                （基线，已知 0.388）
  E2  IDF
  E3  M + IDF
  E4  M + IDF + POS
  E5  (M@β) × IDF      （相乘，而非拼接）

评估：留出 10 段，Spearman(预测, 真人标注)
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
import csv, json, os, sys
import numpy as np

sys.path.insert(0, CODE_DIR)
import spacy
from spacy.tokens import Doc
from role_matrix import DEP2ROLE, ROLES, RI
from scipy.stats import spearmanr

D = LPATH("data", "wordimp")
BASE = ROOT
nlp = spacy.load("en_core_web_md")

TASK = os.path.join(D, "96fb9286-9cbb-421d-9f68-82dc4d30b5ff.csv")
RANK = os.path.join(D, "25ebe4b1-56b2-4792-a3fc-ef291e1784d3.csv")
ASSIGN = os.path.join(D, "5d190ecc-1f05-4440-8d74-f67948e4871c.csv")

META = json.load(open(os.path.join(BASE, "data", "word_vectors_meta.json"), encoding="utf-8"))
WORDS = META["words"]
WIDX = {w: i for i, w in enumerate(WORDS)}
LOGF = np.log(np.array(META["freqs"], dtype=np.float64) + 1.0)
IDF = -(LOGF - LOGF.mean()) / (LOGF.std() + 1e-9)     # 低频 -> 高分
POS_LIST = ["NOUN", "VERB", "ADJ", "ADV", "OTHER"]


def load():
    tasks = {r["id"]: r["content"] for r in csv.DictReader(open(TASK, encoding="utf-8"))}
    a2t = {r["id"]: r["task_id"] for r in csv.DictReader(open(ASSIGN, encoding="utf-8"))}
    agg = {}
    for r in csv.DictReader(open(RANK, encoding="utf-8")):
        tid = a2t.get(r["assignment_id"])
        if tid is None:
            continue
        try:
            wo = json.loads(r["word_order"])
        except Exception:
            continue
        for k, item in enumerate(wo):
            agg.setdefault((tid, item["position"]), []).append(k + 1)
    return tasks, agg


def analyze_doc(tokens):
    orig = nlp.tokenizer
    nlp.tokenizer = lambda text: Doc(nlp.vocab, words=tokens)
    try:
        return nlp(" ".join(tokens))
    finally:
        nlp.tokenizer = orig


def build():
    tasks, agg = load()
    rows = []
    for tid, content in tasks.items():
        tokens = content.split()
        doc = analyze_doc(tokens)
        if len(doc) != len(tokens):
            continue
        n = len(doc)
        y = np.zeros(n)
        for i in range(n):
            lst = agg.get((tid, i))
            if lst:
                y[i] = 1.0 / np.mean(lst)
        M = np.zeros((n, len(ROLES)), dtype=np.float32)
        P = np.zeros((n, len(POS_LIST)), dtype=np.float32)
        idf = np.zeros(n, dtype=np.float32)
        for i, t in enumerate(doc):
            M[i, RI[DEP2ROLE.get(t.dep_, "OTHER")]] = 1.0
            P[i, POS_LIST.index(t.pos_) if t.pos_ in POS_LIST else POS_LIST.index("OTHER")] = 1.0
            k = WIDX.get(t.lemma_.lower())
            idf[i] = IDF[k] if k is not None else 1.5      # 词表外按低频处理
        rows.append({"n": n, "M": M, "P": P, "idf": idf, "y": y})
    return rows


def feat(r, kind):
    if kind == "M":
        return r["M"]
    if kind == "IDF":
        return r["idf"].reshape(-1, 1)
    if kind == "M+IDF":
        return np.concatenate([r["M"], r["idf"].reshape(-1, 1)], axis=1)
    if kind == "M+IDF+POS":
        return np.concatenate([r["M"], r["idf"].reshape(-1, 1), r["P"]], axis=1)
    raise ValueError(kind)


def ridge(X, y, lam=1.0):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


if __name__ == "__main__":
    rows = build()
    print("有效 %d 段，%d 词，重要词 %d 个（%.1f%%）" % (
        len(rows), sum(r["n"] for r in rows),
        int(sum((r["y"] > 0).sum() for r in rows)),
        100 * sum((r["y"] > 0).sum() for r in rows) / sum(r["n"] for r in rows)))

    rng = np.random.default_rng(7)
    idx = rng.permutation(len(rows))
    k = max(1, int(len(rows) * 0.2))
    test = [rows[i] for i in idx[:k]]
    train = [rows[i] for i in idx[k:]]
    print("训练 %d 段 / 留出 %d 段\n" % (len(train), len(test)))

    print("%-12s %8s" % ("特征", "留出 ρ"))
    print("-" * 24)
    for kind in ("M", "IDF", "M+IDF", "M+IDF+POS"):
        Xtr = np.concatenate([feat(r, kind) for r in train], 0)
        ytr = np.concatenate([r["y"] for r in train], 0)
        beta = ridge(Xtr, ytr)
        rhos = []
        for r in test:
            pred = feat(r, kind) @ beta
            if np.std(pred) > 1e-9 and np.std(r["y"]) > 1e-9:
                rhos.append(spearmanr(pred, r["y"]).statistic)
        print("%-12s %+8.3f" % (kind, np.mean(rhos) if rhos else float("nan")))

    # E5：相乘
    Xtr = np.concatenate([r["M"] for r in train], 0)
    ytr = np.concatenate([r["y"] for r in train], 0)
    beta_m = ridge(Xtr, ytr)
    rhos = []
    for r in test:
        base = r["M"] @ beta_m
        z = r["idf"]
        z = (z - z.mean()) / (z.std() + 1e-9)
        pred = base * (1.0 + 0.5 * z)
        if np.std(pred) > 1e-9 and np.std(r["y"]) > 1e-9:
            rhos.append(spearmanr(pred, r["y"]).statistic)
    print("%-12s %+8.3f" % ("M × IDF", np.mean(rhos) if rhos else float("nan")))

    # 诊断：IDF 单独和标注的相关
    print("\n诊断：")
    for name, getter in (("IDF", lambda r: r["idf"]),
                         ("成分分", lambda r: r["M"] @ beta_m)):
        rhos = [spearmanr(getter(r), r["y"]).statistic for r in rows
                if np.std(getter(r)) > 1e-9 and np.std(r["y"]) > 1e-9]
        print("  %-6s 与真人标注 平均 ρ = %+.3f" % (name, np.mean(rhos)))
