# -*- coding: utf-8 -*-
"""
再加两个特征：段内重复次数（切题度）、专有名词/数字（实体）。

上一轮：M + IDF + POS = 0.502
这一轮试：
  + TF      该词在整段里出现几次（log 压缩）—— 对应"这段话在讲什么"
  + PROPN   是不是专有名词
  + NUM     是不是数字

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
from collections import Counter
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
WIDX = {w: i for i, w in enumerate(META["words"])}
LOGF = np.log(np.array(META["freqs"], dtype=np.float64) + 1.0)
IDF = -(LOGF - LOGF.mean()) / (LOGF.std() + 1e-9)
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

        lem = [t.lemma_.lower() for t in doc]
        tf_count = Counter(lem)

        M = np.zeros((n, len(ROLES)), dtype=np.float32)
        P = np.zeros((n, len(POS_LIST)), dtype=np.float32)
        idf = np.zeros(n, dtype=np.float32)
        tf = np.zeros(n, dtype=np.float32)
        propn = np.zeros(n, dtype=np.float32)
        num = np.zeros(n, dtype=np.float32)

        for i, t in enumerate(doc):
            M[i, RI[DEP2ROLE.get(t.dep_, "OTHER")]] = 1.0
            P[i, POS_LIST.index(t.pos_) if t.pos_ in POS_LIST else POS_LIST.index("OTHER")] = 1.0
            k = WIDX.get(lem[i])
            idf[i] = IDF[k] if k is not None else 1.5
            tf[i] = np.log1p(tf_count[lem[i]])
            propn[i] = 1.0 if t.pos_ == "PROPN" else 0.0
            num[i] = 1.0 if t.pos_ == "NUM" or t.like_num else 0.0

        rows.append({"n": n, "M": M, "P": P, "idf": idf, "tf": tf,
                     "propn": propn, "num": num, "y": y})
    return rows


def feat(r, kind):
    c1 = lambda v: v.reshape(-1, 1)
    if kind == "M+IDF+POS":
        return np.concatenate([r["M"], c1(r["idf"]), r["P"]], axis=1)
    if kind == "+TF":
        return np.concatenate([r["M"], c1(r["idf"]), r["P"], c1(r["tf"])], axis=1)
    if kind == "+ENT":
        return np.concatenate([r["M"], c1(r["idf"]), r["P"], c1(r["tf"]),
                               c1(r["propn"]), c1(r["num"])], axis=1)
    if kind == "onlyTF":
        return c1(r["tf"])
    raise ValueError(kind)


def ridge(X, y, lam=1.0):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


if __name__ == "__main__":
    rows = build()
    print("有效 %d 段，%d 词\n" % (len(rows), sum(r["n"] for r in rows)))

    rng = np.random.default_rng(7)
    idx = rng.permutation(len(rows))
    k = max(1, int(len(rows) * 0.2))
    test = [rows[i] for i in idx[:k]]
    train = [rows[i] for i in idx[k:]]
    print("训练 %d 段 / 留出 %d 段\n" % (len(train), len(test)))

    print("%-14s %8s" % ("特征", "留出 ρ"))
    print("-" * 26)
    for kind in ("onlyTF", "M+IDF+POS", "+TF", "+ENT"):
        Xtr = np.concatenate([feat(r, kind) for r in train], 0)
        ytr = np.concatenate([r["y"] for r in train], 0)
        beta = ridge(Xtr, ytr)
        rhos = []
        for r in test:
            pred = feat(r, kind) @ beta
            if np.std(pred) > 1e-9 and np.std(r["y"]) > 1e-9:
                rhos.append(spearmanr(pred, r["y"]).statistic)
        print("%-14s %+8.3f" % (kind, np.mean(rhos) if rhos else float("nan")))

    # 诊断：各单项与标注的相关
    print("\n诊断（全部 50 段）：")
    Xtr = np.concatenate([r["M"] for r in rows], 0)
    ytr = np.concatenate([r["y"] for r in rows], 0)
    bm = ridge(Xtr, ytr)
    for name, getter in (("成分分", lambda r: r["M"] @ bm),
                         ("TF 切题", lambda r: r["tf"]),
                         ("IDF 罕见", lambda r: r["idf"]),
                         ("专名", lambda r: r["propn"]),
                         ("数字", lambda r: r["num"])):
        rr = [spearmanr(getter(r), r["y"]).statistic for r in rows
              if np.std(getter(r)) > 1e-9 and np.std(r["y"]) > 1e-9]
        print("  %-8s ρ = %+.3f" % (name, np.mean(rr)))
