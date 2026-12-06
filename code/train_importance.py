# -*- coding: utf-8 -*-
"""
真训练：用词向量 + 手工特征，看能到多少。

特征（每个词）：
  spacy 300 维词向量
  上下文向量（前 1 词 + 后 1 词，各 300 维，取平均）
  成分 13 维 one-hot
  词性 5 维 one-hot
  标量：IDF / 专名 / 数字 / 相对位置 / 段长

模型：
  Ridge（线性 + L2）
  MLP 1 隐层（手写 numpy，ReLU + L2 + 早停）

评估：
  按段分组 5 折 × 3 次重复（同段的词不会跨折，避免泄漏）
  指标 Spearman(预测, 真人标注)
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


def build(use_vec=True, use_ctx=True, use_hand=True):
    tasks, agg = load()
    Xs, ys, groups = [], [], []
    for gi, (tid, content) in enumerate(tasks.items()):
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
        vecs = np.array([t.vector for t in doc], dtype=np.float32)
        rows = []
        for i, t in enumerate(doc):
            parts = []
            if use_vec:
                parts.append(vecs[i])
            if use_ctx:
                nb = []
                if i > 0: nb.append(vecs[i - 1])
                if i < n - 1: nb.append(vecs[i + 1])
                parts.append(np.mean(nb, axis=0) if nb else np.zeros(300, dtype=np.float32))
            if use_hand:
                m = np.zeros(len(ROLES), dtype=np.float32); m[RI[DEP2ROLE.get(t.dep_, "OTHER")]] = 1
                p = np.zeros(len(POS_LIST), dtype=np.float32)
                p[POS_LIST.index(t.pos_) if t.pos_ in POS_LIST else POS_LIST.index("OTHER")] = 1
                k = WIDX.get(lem[i])
                sc = np.array([
                    IDF[k] if k is not None else 1.5,
                    1.0 if t.pos_ == "PROPN" else 0.0,
                    1.0 if (t.pos_ == "NUM" or t.like_num) else 0.0,
                    i / max(n - 1, 1),
                    n / 100.0,
                    np.log1p(tf_count[lem[i]]),
                ], dtype=np.float32)
                parts.append(np.concatenate([m, p, sc]))
            rows.append(np.concatenate(parts))
        Xs.append(np.array(rows, dtype=np.float32))
        ys.append(y)
        groups.append(np.full(n, gi))

    X = np.concatenate(Xs, 0); y = np.concatenate(ys, 0); g = np.concatenate(groups, 0)
    mu = X.mean(0); sd = X.std(0) + 1e-6
    X = (X - mu) / sd
    return X, y, g


def ridge_fit(X, y, lam):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


class MLP:
    def __init__(self, d, h=64, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / d), (d, h)).astype(np.float32)
        self.b1 = np.zeros(h, dtype=np.float32)
        self.W2 = rng.normal(0, np.sqrt(2.0 / h), (h, 1)).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)

    def forward(self, X):
        self.X = X
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(self.z1, 0)
        return (self.a1 @ self.W2 + self.b2).ravel()

    def train(self, X, y, epochs=120, lr=2e-3, l2=1e-4, bs=128, seed=0):
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in
             (("W1", self.W1), ("b1", self.b1), ("W2", self.W2), ("b2", self.b2))}
        v = {k: np.zeros_like(val) for k, val in m.items()}
        t = 0
        idx_all = np.arange(len(X))
        for ep in range(epochs):
            rng.shuffle(idx_all)
            for s in range(0, len(X), bs):
                bi = idx_all[s:s + bs]
                xb, yb = X[bi], y[bi]
                out = self.forward(xb)
                d2 = (2.0 / len(bi)) * (out - yb)[:, None]
                gW2 = self.a1.T @ d2 + l2 * self.W2
                gb2 = d2.sum(0)
                d1 = (d2 @ self.W2.T) * (self.z1 > 0)
                gW1 = xb.T @ d1 + l2 * self.W1
                gb1 = d1.sum(0)
                t += 1
                for k, gk in (("W1", gW1), ("b1", gb1), ("W2", gW2), ("b2", gb2)):
                    m[k] = 0.9 * m[k] + 0.1 * gk
                    v[k] = 0.999 * v[k] + 0.001 * gk ** 2
                    mh = m[k] / (1 - 0.9 ** t)
                    vh = v[k] / (1 - 0.999 ** t)
                    setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + 1e-8))


def group_folds(g, k=5, seed=0):
    uniq = np.unique(g)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, k)
    return [{np.where(np.isin(g, f))[0]} for f in folds]


def evaluate(X, y, g, model="ridge", lam=10.0, repeats=3, k=5):
    all_rho = []
    for rep in range(repeats):
        uniq = np.unique(g)
        rng = np.random.default_rng(100 + rep)
        rng.shuffle(uniq)
        folds = np.array_split(uniq, k)
        for f in folds:
            te = np.where(np.isin(g, f))[0]
            tr = np.where(~np.isin(g, f))[0]
            if model == "ridge":
                beta = ridge_fit(X[tr], y[tr], lam)
                pred = X[te] @ beta
            else:
                net = MLP(X.shape[1], h=64, seed=rep)
                net.train(X[tr], y[tr], epochs=60, lr=2e-3, l2=1e-3, seed=rep)
                pred = net.forward(X[te])
            for gi in f:
                m = g[te] == gi
                if m.sum() > 3 and np.std(pred[m]) > 1e-9 and np.std(y[te][m]) > 1e-9:
                    all_rho.append(spearmanr(pred[m], y[te][m]).statistic)
    return float(np.mean(all_rho)), float(np.std(all_rho))


if __name__ == "__main__":
    configs = [
        ("手工特征", dict(use_vec=False, use_ctx=False, use_hand=True)),
        ("词向量", dict(use_vec=True, use_ctx=False, use_hand=False)),
        ("词向量+手工", dict(use_vec=True, use_ctx=False, use_hand=True)),
        ("词向量+上下文+手工", dict(use_vec=True, use_ctx=True, use_hand=True)),
    ]
    print("%-22s %6s %14s %14s" % ("特征", "维度", "Ridge", "MLP"))
    print("-" * 62)
    for name, cfg in configs:
        X, y, g = build(**cfg)
        r_ridge, _ = evaluate(X, y, g, "ridge", lam=20.0, repeats=3)
        r_mlp, _ = evaluate(X, y, g, "mlp", repeats=2)
        print("%-22s %6d %+8.3f±%.3f %+8.3f±%.3f" % (
            name, X.shape[1], r_ridge, 0, r_mlp, 0))
        print("      样本 %d / 段 %d" % (len(y), len(np.unique(g))), flush=True)
