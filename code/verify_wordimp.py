# -*- coding: utf-8 -*-
"""
用真人标注检验：角色能否预测「哪个词重要」？

数据：Word Importance Dataset（Charles University 2024, CC BY 4.0）
    50 段文本 × 约 60 词，多个标注者挑出最重要的约 10% 并排序。
    标注只给「前 10%」，其余词并列末位——所以这是「重点识别」任务，不是全序。

检验两件事：
  ① 角色富集：被标为重要的词，在角色分布上是否显著偏向某几类
  ② 预测力：用角色矩阵预测真人标注的排名，Spearman 多少
     对照：位置 t 能预测多少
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
import csv, json, glob, os, sys
import numpy as np

sys.path.insert(0, CODE_DIR)
import spacy
from spacy.tokens import Doc
from role_matrix import DEP2ROLE, ROLES, RI, BETA
from scipy.stats import spearmanr

D = LPATH("data", "wordimp")
nlp = spacy.load("en_core_web_md")

TASK = os.path.join(D, "96fb9286-9cbb-421d-9f68-82dc4d30b5ff.csv")
RANK = os.path.join(D, "25ebe4b1-56b2-4792-a3fc-ef291e1784d3.csv")
ASSIGN = os.path.join(D, "5d190ecc-1f05-4440-8d74-f67948e4871c.csv")


def load():
    tasks = {}
    with open(TASK, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tasks[r["id"]] = r["content"]
    # 关键：ranking.assignment_id → assignment.id → assignment.task_id
    a2t = {}
    with open(ASSIGN, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            a2t[r["id"]] = r["task_id"]
    agg = {}                       # (task_id, position) -> [排名列表]
    miss = 0
    with open(RANK, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tid = a2t.get(r["assignment_id"])
            if tid is None:
                miss += 1
                continue
            try:
                wo = json.loads(r["word_order"])
            except Exception:
                continue
            for k, item in enumerate(wo):
                agg.setdefault((tid, item["position"]), []).append(k + 1)
    if miss:
        print("警告：%d 条 ranking 找不到对应 assignment" % miss)
    return tasks, agg


def analyze_doc(tokens):
    """用预分词构造 Doc：覆盖 tokenizer，让后续 pipe 正常跑（直接 Doc + 手动调 pipe 会失败）"""
    orig = nlp.tokenizer
    nlp.tokenizer = lambda text: Doc(nlp.vocab, words=tokens)
    try:
        doc = nlp(" ".join(tokens))
    finally:
        nlp.tokenizer = orig
    return doc


def main():
    tasks, agg = load()
    print("文本 %d 段，标注条目 %d 个位置" % (len(tasks), len(agg)))

    role_hit = {r: [0, 0] for r in ROLES}      # [被标为重要的次数, 总次数]
    rows = []
    for tid, content in tasks.items():
        tokens = content.split()
        doc = analyze_doc(tokens)
        if len(doc) != len(tokens):
            continue
        n = len(doc)
        # 真人分数：被选中 -> 1/(平均排名)，未选中 -> 0
        y = np.zeros(n, dtype=np.float64)
        for i in range(n):
            lst = agg.get((tid, i))
            if lst:
                y[i] = 1.0 / np.mean(lst)
        M = np.zeros((n, len(ROLES)), dtype=np.float32)
        for i, t in enumerate(doc):
            r = DEP2ROLE.get(t.dep_, "OTHER")
            M[i, RI[r]] = 1.0
            role_hit[r][1] += 1
            if y[i] > 0:
                role_hit[r][0] += 1
        rows.append({"tid": tid, "n": n, "M": M, "y": y,
                     "t": np.linspace(0, 1, n),
                     "pos": [t.pos_ for t in doc]})

    print("有效文本 %d 段，%d 词\n" % (len(rows), sum(r["n"] for r in rows)))

    # ---------- ① 角色富集 ----------
    print("【角色富集】被标为重要的比例（整体基准 = 所有词中重要词占比）")
    tot_hit = sum(v[0] for v in role_hit.values())
    tot_all = sum(v[1] for v in role_hit.values())
    base = tot_hit / max(tot_all, 1)
    print("  整体基准：%d/%d = %.1f%%\n" % (tot_hit, tot_all, 100 * base))
    print("  %-8s %8s %8s %8s" % ("角色", "重要数", "总数", "富集倍数"))
    for r in sorted(ROLES, key=lambda x: -(role_hit[x][0] / max(role_hit[x][1], 1))):
        h, a = role_hit[r]
        if a < 20:
            continue
        rate = h / a
        print("  %-8s %8d %8d %8.2fx" % (r, h, a, rate / max(base, 1e-9)))

    # ---------- ② 预测力 ----------
    def stack(kind, rs):
        Xs, ys = [], []
        for r in rs:
            if kind == "P":
                X = r["t"].reshape(-1, 1)
            elif kind == "D":
                X = r["M"]
            Xs.append(X); ys.append(r["y"])
        return np.concatenate(Xs, 0), np.concatenate(ys, 0)

    rng = np.random.default_rng(7)
    idx = rng.permutation(len(rows))
    k = max(1, int(len(rows) * 0.2))
    test = [rows[i] for i in idx[:k]]
    train = [rows[i] for i in idx[k:]]

    print("\n【预测力】用角色矩阵预测真人标注（留出 %d 段）" % len(test))
    for kind, label in (("P", "位置 t"), ("D", "句法角色")):
        Xtr, ytr = stack(kind, train)
        lam = 1.0
        beta = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
        rhos = []
        for r in test:
            pred = stack(kind, [r])[0] @ beta
            if np.std(pred) > 1e-9 and np.std(r["y"]) > 1e-9:
                rhos.append(spearmanr(pred, r["y"]).statistic)
        print("  %-8s ρ = %+.3f" % (label, np.mean(rhos) if rhos else float("nan")))

    # 直接用先验 β（不拟合），看能不能零成本区分
    rhos = []
    for r in test:
        pred = r["M"] @ BETA
        if np.std(pred) > 1e-9 and np.std(r["y"]) > 1e-9:
            rhos.append(spearmanr(pred, r["y"]).statistic)
    print("  %-8s ρ = %+.3f   （不训练，直接用先验）" % ("手工 β", np.mean(rhos)))


if __name__ == "__main__":
    main()
