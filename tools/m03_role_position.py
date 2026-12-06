# -*- coding: utf-8 -*-
"""
复现实验 03：位置 vs 角色 —— 「位置不携带信息，只携带逻辑关系」这条主张的检验。

A. role_experiment.py 原实验：260 句，五种特征设定预测 TextRank 权重
   P 位置 / D 句法角色13 / S 语义角色18 / DS 拼接 / DSN 加新颖分
   留出 20% 句，报平均 Spearman ρ + 拟合出的角色 β。

B. check_position_effect.py 原实验：把 20 句的 (位置, 权重) 叠在一起分 10 箱，
   看位置上的权重均值是否稳定（若位置有规律，曲线应稳定且方差小）。

输出：
   metrics/m03_role_position.json
   figures/fig06_role_vs_position.png
   figures/fig07_position_bins.png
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
import os, sys, json, random
import numpy as np
from scipy.stats import spearmanr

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

res = {}
LABEL = {"P": "位置 t", "D": "句法角色 13", "S": "语义角色 18",
         "DS": "句法+语义 31", "DSN": "句法+语义+新颖 32"}


def part_a():
    import role_experiment as R
    from role_matrix import ROLES
    sents = R.load_sents(260)
    print("候选 %d 句，分析中…" % len(sents), flush=True)
    rows = R.build_dataset(sents)
    print("有效 %d 句，%d 词" % (len(rows), sum(r["n"] for r in rows)), flush=True)

    random.Random(2026).shuffle(rows)
    k = max(1, int(len(rows) * 0.2))
    test, train = rows[:k], rows[k:]

    out, betas = {}, {}
    for kind in ("P", "D", "S", "DS", "DSN"):
        rho, beta = R.evaluate(train, test, kind)
        out[kind] = round(float(rho), 4)
        betas[kind] = beta

    bd = betas["D"]
    role_beta = {ROLES[i]: round(float(bd[i]), 4) for i in np.argsort(-np.abs(bd))}
    bds = betas["DS"]
    nd = 13
    md = float(np.abs(bds[:nd]).sum()); ms = float(np.abs(bds[nd:]).sum())

    res["A_five_settings"] = {
        "n_sentences": len(rows), "n_words": int(sum(r["n"] for r in rows)),
        "n_train": len(train), "n_test": len(test),
        "holdout_rho": out,
        "target": "analyze() 的 TextRank 中心性权重（系统自认权重，非真人金标准）",
        "fitted_role_beta_D": role_beta,
        "DS_contribution": {"syntax_pct": round(100 * md / (md + ms), 1),
                            "semantic_pct": round(100 * ms / (md + ms), 1)},
    }

    # 图 6
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    ks = list(out.keys())
    axes[0].bar([LABEL[k] for k in ks], [out[k] for k in ks], color="#4C72B0")
    for i, k in enumerate(ks):
        axes[0].text(i, out[k] + 0.01, "%.3f" % out[k], ha="center", fontsize=9)
    axes[0].set_ylabel("留出 Spearman ρ")
    axes[0].set_title("预测词权重：位置 vs 角色 vs 语义")
    axes[0].tick_params(axis="x", rotation=20)

    names = list(role_beta.keys())
    vals = [role_beta[n] for n in names]
    axes[1].barh(names[::-1], vals[::-1], color="#55A868")
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_xlabel("拟合 β")
    axes[1].set_title("句法角色拟合权重（预测 TextRank）")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig06_role_vs_position.png"), dpi=150)
    plt.close(fig)


def part_b():
    from weight_curve import sent_multi_weights
    from analyze_sentence_mlp import DEMO, LOGIC
    NB = 10
    acc = {k: [[] for _ in range(NB)] for k in range(3)}
    tot = [[] for _ in range(NB)]
    used = 0
    for s in DEMO:
        toks, Wk, S = sent_multi_weights(s)
        if toks is None or len(toks) < 3:
            continue
        used += 1
        n = len(toks)
        t = np.linspace(0.0, 1.0, n)
        tw = Wk.sum(1); tw = tw / (tw.max() + 1e-9)
        for i in range(n):
            b = min(int(t[i] * NB), NB - 1)
            tot[b].append(tw[i])
            for k in range(3):
                col = Wk[:, k]
                if col.max() > 1e-6:
                    acc[k][b].append(col[i] / col.max())

    table = []
    for b in range(NB):
        row = {"bin": "%.1f-%.1f" % (b / NB, (b + 1) / NB), "n": len(tot[b])}
        row["total_mean"] = round(float(np.mean(tot[b])), 4) if tot[b] else None
        row["total_std"] = round(float(np.std(tot[b])), 4) if tot[b] else None
        for k in range(3):
            v = acc[k][b]
            row[LOGIC[k] + "_mean"] = round(float(np.mean(v)), 4) if len(v) >= 2 else None
            row[LOGIC[k] + "_std"] = round(float(np.std(v)), 4) if len(v) >= 2 else None
        table.append(row)

    # 位置与总权重的相关
    ts, ws = [], []
    for b in range(NB):
        for v in tot[b]:
            ts.append((b + 0.5) / NB); ws.append(v)
    r_tot = float(np.corrcoef(ts, ws)[0, 1]) if len(ts) > 3 else None
    per_k = {}
    for k in range(3):
        t2, w2 = [], []
        for b in range(NB):
            for v in acc[k][b]:
                t2.append((b + 0.5) / NB); w2.append(v)
        per_k[LOGIC[k]] = round(float(np.corrcoef(t2, w2)[0, 1]), 4) if len(t2) > 3 else None

    res["B_position_bins"] = {
        "n_sentences": used, "n_bins": NB, "table": table,
        "corr_position_vs_total_weight": None if r_tot is None else round(r_tot, 4),
        "corr_position_vs_class_weight": per_k,
        "note": "句内归一化到 0~1 后按位置分箱；均值平坦+方差大 = 位置不携带信息",
    }

    # 图 7
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    xs = np.arange(NB)
    m = [r["total_mean"] or 0 for r in table]
    s = [r["total_std"] or 0 for r in table]
    ax.errorbar(xs, m, yerr=s, marker="o", capsize=4, color="#4C72B0",
                label="总权重（均值±标准差）")
    for k, c in zip(range(3), ["#C44E52", "#55A868", "#8172B2"]):
        mk = [r[LOGIC[k] + "_mean"] or 0 for r in table]
        ax.plot(xs, mk, marker="s", ms=3, lw=1, color=c, label=LOGIC[k] + " 类权重均值")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["bin"] for r in table], rotation=45, fontsize=8)
    ax.set_xlabel("句内相对位置 t")
    ax.set_ylabel("句内归一化权重")
    ax.set_title("权重随位置的变化（20 句叠加）\n位置与总权重相关 r = %s" %
                 ("%.3f" % r_tot if r_tot is not None else "NA"))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig07_position_bins.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    part_a()
    part_b()
    os.makedirs(os.path.join(OUT, "metrics"), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "metrics", "m03_role_position.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
