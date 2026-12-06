# -*- coding: utf-8 -*-
"""
复现实验 06b：与历史口径对齐的压缩评测（自标种子集 seed_news_10.json）。

历史记录（会话日志 line 4690/4692）报告：
    「保留每段前 20% 的词 → 真人重要词平均召回 77.9%，精确 55.0%」
该数字来自 10 段自标新闻（段号 259~300），每段 7~9 个重要词。

本脚本用同一批数据、同样的 20% 口径重跑，并区分两种打分方式：
  (1) rule  当前成品规则权重（角色先验 × 词频 × 代词降权），无训练、无泄漏
  (2) ridge 在同样这 10 段上训练 24 维 Ridge β 再评估（与历史口径一致，但
      训练集 = 评测集，存在乐观偏差）

目的：如实区分「真实泛化能力」与「历史口径下的数字」。

输出：metrics/m06b_seed_eval.json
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
import numpy as np

BASE = ROOT
OUT = ROOT
sys.path.insert(0, BASE)

from serve_ui import analyze_text
import train_seed as T

SEED = os.path.join(BASE, "data", "wordimp", "seed_news_10.json")


def align(toks, seq):
    cand = [(i, t) for i, t in enumerate(toks) if re.fullmatch(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", t)]
    if len(cand) != len(seq):
        return None
    for (i, t), s in zip(cand, seq):
        if t.lower() != s.lower():
            return None
    return [i for i, _ in cand]


def main():
    d = json.load(open(SEED, encoding="utf-8"))
    data = T.load_seed()

    # 训练 Ridge β（全 10 段，历史口径）
    feats, ys = [], []
    for tid, tokens, y in data:
        X, _ = T.featurize(tokens, y)
        feats.append(X); ys.append(y)
    allX = np.concatenate(feats); ally = np.concatenate(ys)
    mu = allX.mean(0); sd = allX.std(0) + 1e-6
    beta = T.ridge((allX - mu) / sd, ally, lam=5.0)

    # 留一段训练的 β（无泄漏的 Ridge）
    beta_loo = {}
    for i, (tid, tokens, y) in enumerate(data):
        tr = [j for j in range(len(data)) if j != i]
        Xtr = np.concatenate([feats[j] for j in tr])
        ytr = np.concatenate([ys[j] for j in tr])
        m2 = Xtr.mean(0); s2 = Xtr.std(0) + 1e-6
        beta_loo[tid] = (T.ridge((Xtr - m2) / s2, ytr, lam=5.0), m2, s2)

    rows = []
    for tid, item in d.items():
        tokens = item["tokens"]
        imp = set(item["important"])
        content = " ".join(tokens)
        res = analyze_text(content)
        if "error" in res:
            rows.append({"tid": tid, "error": res["error"]}); continue
        seq = [None] * len(res["tokens"])
        for r in res["tokens"]:
            seq[r["idx"]] = r["w"].lower()
        orig = align(tokens, seq)
        if orig is None:
            rows.append({"tid": tid, "error": "分词无法对齐", "n_tokens": len(tokens),
                         "n_spacy": len(seq)})
            continue
        n = len(seq)
        imp_j = {j for j, o in enumerate(orig) if o in imp}

        # (1) 规则权重
        score_rule = np.zeros(n)
        for r in res["tokens"]:
            score_rule[r["idx"]] = r["score"]
        # (2) Ridge β（需要同样分词，用 spaCy 重新分析原文 token 序列）
        X, _ = T.featurize(tokens, [1.0 if i in imp else 0.0 for i in range(len(tokens))])
        pred_full = ((X - mu) / sd) @ beta          # 长度 = len(tokens)
        score_ridge = np.array([pred_full[o] for o in orig])
        # (3) 留一段 Ridge
        b2, m2, s2 = beta_loo[tid]
        pred_loo = ((X - m2) / s2) @ b2
        score_loo = np.array([pred_loo[o] for o in orig])

        k = max(1, int(round(n * 0.2)))
        out = {"tid": tid, "n_words": n, "n_important": len(imp_j), "keep": k}
        for tag, sc in (("rule", score_rule), ("ridge", score_ridge), ("ridge_loo", score_loo)):
            top = set(np.argsort(-sc)[:k].tolist())
            hit = len(top & imp_j)
            out["recall_" + tag] = round(hit / max(len(imp_j), 1), 4)
            out["precision_" + tag] = round(hit / max(k, 1), 4)
        rows.append(out)

    ok = [r for r in rows if "recall_rule" in r]
    summary = {}
    for tag in ("rule", "ridge", "ridge_loo"):
        summary[tag] = {
            "mean_recall": round(float(np.mean([r["recall_" + tag] for r in ok])), 4),
            "mean_precision": round(float(np.mean([r["precision_" + tag] for r in ok])), 4),
        }
    res = {"n_segments": len(d), "n_evaluated": len(ok), "ratio": 0.2,
           "history_reported": {"mean_recall": 0.779, "mean_precision": 0.550},
           "recomputed": summary, "per_segment": rows,
           "note": "历史数字与 ridge 口径最接近（同一批数据训练+评测）；rule 为无泄漏的当前成品"}
    json.dump(res, open(os.path.join(OUT, "metrics", "m06b_seed_eval.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
