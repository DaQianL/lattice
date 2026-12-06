# -*- coding: utf-8 -*-
"""
复现实验 06c：成品该用「规则权重」还是「训练权重」？
在 Word Importance Dataset（50 段真人排序标注）上，按段留一训练 24 维 Ridge，
与当前成品的规则权重做同口径 top-20% 召回/精确对比。

为什么做这个实验：
  成品 serve_ui.py 把训练出来的 β 换成了手写规则权重，理由是
  「10 段 529 词训 23 维，系数过拟合（学出"主语比谓语重要"）」。
  但 m06b 显示：在自标 10 段上，LOO-Ridge（76.4%/59.3%）明显好于规则权重
  （48.9%/38.8%）。本实验在另一批独立数据上再验证一次。

说明：本脚本复制了 verify_wordimp3.build() 的特征构造逻辑（只为保留 tid，
便于与成品接口的输出对齐），特征定义与原脚本一致。

输出：metrics/m06c_rule_vs_ridge.json, figures/fig12_rule_vs_ridge.png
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
import os, sys, json, re
from collections import Counter
import numpy as np

BASE = ROOT
OUT = ROOT
sys.path.insert(0, BASE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

from serve_ui import analyze_text
import verify_wordimp3 as V
from role_matrix import DEP2ROLE, ROLES, RI


def build_with_tid():
    tasks, agg = V.load()
    rows = []
    for tid, content in tasks.items():
        tokens = content.split()
        doc = V.analyze_doc(tokens)
        if len(doc) != len(tokens):
            continue
        n = len(doc)
        y = np.zeros(n)
        for i in range(n):
            lst = agg.get((tid, i))
            if lst:
                y[i] = 1.0 / np.mean(lst)
        lem = [t.lemma_.lower() for t in doc]
        tfc = Counter(lem)
        M = np.zeros((n, len(ROLES)), dtype=np.float32)
        P = np.zeros((n, len(V.POS_LIST)), dtype=np.float32)
        idf = np.zeros(n, dtype=np.float32)
        tf = np.zeros(n, dtype=np.float32)
        propn = np.zeros(n, dtype=np.float32)
        num = np.zeros(n, dtype=np.float32)
        for i, t in enumerate(doc):
            M[i, RI[DEP2ROLE.get(t.dep_, "OTHER")]] = 1.0
            P[i, V.POS_LIST.index(t.pos_) if t.pos_ in V.POS_LIST else V.POS_LIST.index("OTHER")] = 1.0
            k = V.WIDX.get(lem[i])
            idf[i] = V.IDF[k] if k is not None else 1.5
            tf[i] = np.log1p(tfc[lem[i]])
            propn[i] = 1.0 if t.pos_ == "PROPN" else 0.0
            num[i] = 1.0 if t.pos_ == "NUM" or t.like_num else 0.0
        rows.append({"tid": tid, "tokens": tokens, "n": n, "M": M, "P": P, "idf": idf,
                     "tf": tf, "propn": propn, "num": num, "y": y})
    return rows


def align(toks, seq):
    cand = [(i, t) for i, t in enumerate(toks) if re.fullmatch(r"[A-Za-z]+", t)]
    if len(cand) != len(seq):
        return None
    for (i, t), s in zip(cand, seq):
        if t.lower() != s.lower():
            return None
    return [i for i, _ in cand]


def feat(r):
    return np.concatenate([r["M"], r["P"], r["idf"].reshape(-1, 1), r["tf"].reshape(-1, 1),
                           r["propn"].reshape(-1, 1), r["num"].reshape(-1, 1)], axis=1)


def main():
    rows = build_with_tid()
    print("可用段 %d" % len(rows), flush=True)

    # 成品规则权重（逐段）
    rule_scores, keep = [], []
    for r in rows:
        res = analyze_text(" ".join(r["tokens"]))
        if "error" in res:
            rule_scores.append(None); keep.append(False); continue
        seq = [None] * len(res["tokens"])
        for t in res["tokens"]:
            seq[t["idx"]] = t["w"].lower()
        orig = align(r["tokens"], seq)
        if orig is None:
            rule_scores.append(None); keep.append(False); continue
        s = np.zeros(r["n"])
        for t in res["tokens"]:
            s[t["idx"]] = t["score"]
        rule_scores.append(s); keep.append(True)

    res_rows = []
    for i, r in enumerate(rows):
        if not keep[i]:
            continue
        tr = [j for j in range(len(rows)) if j != i and keep[j]]
        Xtr = np.concatenate([feat(rows[j]) for j in tr], 0)
        ytr = np.concatenate([rows[j]["y"] for j in tr], 0)
        beta = V.ridge(Xtr, ytr)
        pr = feat(r) @ beta
        n = r["n"]
        k = max(1, int(round(n * 0.2)))
        y = r["y"]
        imp_a = {j for j in range(n) if y[j] > 0}
        imp_b = set(np.argsort(-y)[:k].tolist())
        out = {"tid": r["tid"], "n": n, "k": k}
        for tag, sc in (("rule", rule_scores[i]), ("ridge_loo", pr)):
            top = set(np.argsort(-sc)[:k].tolist())
            for lab, imp in (("a", imp_a), ("b", imp_b)):
                hit = len(top & imp)
                out["rec_%s_%s" % (tag, lab)] = hit / max(len(imp), 1)
                out["prec_%s_%s" % (tag, lab)] = hit / max(len(top), 1)
        res_rows.append(out)

    def m(key):
        return round(float(np.mean([r[key] for r in res_rows])), 4)

    summary = {
        "n_segments": len(res_rows),
        "rule": {"recall_labeled": m("rec_rule_a"), "precision_labeled": m("prec_rule_a"),
                 "recall_top20": m("rec_rule_b"), "precision_top20": m("prec_rule_b")},
        "ridge_loo": {"recall_labeled": m("rec_ridge_loo_a"),
                      "precision_labeled": m("prec_ridge_loo_a"),
                      "recall_top20": m("rec_ridge_loo_b"),
                      "precision_top20": m("prec_ridge_loo_b")},
        "random_baseline": {"recall_top20": 0.20, "precision_top20": 0.20},
    }
    res = {"summary": summary, "per_segment": res_rows}
    json.dump(res, open(os.path.join(OUT, "metrics", "m06c_rule_vs_ridge.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    labels = ["召回(标注词)", "精确(标注词)", "召回(top20)", "精确(top20)"]
    rule_v = [summary["rule"]["recall_labeled"], summary["rule"]["precision_labeled"],
              summary["rule"]["recall_top20"], summary["rule"]["precision_top20"]]
    ridge_v = [summary["ridge_loo"]["recall_labeled"], summary["ridge_loo"]["precision_labeled"],
               summary["ridge_loo"]["recall_top20"], summary["ridge_loo"]["precision_top20"]]
    x = np.arange(4); w = 0.35
    ax.bar(x - w / 2, rule_v, w, label="成品规则权重", color="#4C72B0")
    ax.bar(x + w / 2, ridge_v, w, label="24 维 Ridge（按段留一）", color="#55A868")
    for i in range(4):
        ax.text(i - w / 2, rule_v[i] + 0.01, "%.3f" % rule_v[i], ha="center", fontsize=8)
        ax.text(i + w / 2, ridge_v[i] + 0.01, "%.3f" % ridge_v[i], ha="center", fontsize=8)
    ax.axhline(0.2, color="crimson", ls="--", lw=1, label="随机基线 0.20")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("比例")
    ax.set_title("保留前 20%% 词：规则权重 vs 训练权重\n（Word Importance，%d 段）" % len(res_rows))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig12_rule_vs_ridge.png"), dpi=150)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
