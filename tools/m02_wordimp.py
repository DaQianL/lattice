# -*- coding: utf-8 -*-
"""
复现实验 02：词重要性（信息权重）模型评估 + 残差图。

A. 自标种子集 seed_news_10.json（10 段说明文，多人标注的重要词）
   24 维手工特征 + Ridge，留一段交叉验证（LOO），报每折 Spearman ρ。
   —— 这是 train_seed.py 的原始实验。

B. Word Importance Dataset（真人排序标注，50 段）
   特征消融：onlyTF / M+IDF+POS / +TF / +ENT
   留出 20% 段，报 Spearman ρ；并导出「预测 vs 真人」与残差分布。

输出：
   metrics/m02_wordimp.json
   figures/fig03_loo_rho.png
   figures/fig04_residual.png
   figures/fig05_feature_ablation.png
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
import os, sys, json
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


def part_a():
    import train_seed as T
    data = T.load_seed()
    feats = []
    for tid, tokens, y in data:
        X, _ = T.featurize(tokens, y)
        feats.append((tid, X, y))
    mu = np.concatenate([f for _, f, _ in feats]).mean(0)
    sd = np.concatenate([f for _, f, _ in feats]).std(0) + 1e-6
    feats = [(tid, (X - mu) / sd, y) for tid, X, y in feats]

    rows, rhos = [], []
    for i, (tid, X, y) in enumerate(feats):
        tr = [j for j in range(len(feats)) if j != i]
        Xtr = np.concatenate([feats[j][1] for j in tr])
        ytr = np.concatenate([feats[j][2] for j in tr])
        beta = T.ridge(Xtr, ytr)
        pred = X @ beta
        rho = spearmanr(pred, y).statistic if np.std(pred) > 1e-9 else float("nan")
        rhos.append(rho)
        rows.append({"tid": tid, "n_words": int(len(y)), "n_important": int(y.sum()),
                     "rho": None if np.isnan(rho) else round(float(rho), 4)})
    valid = [r for r in rhos if not np.isnan(r)]

    # 对照：只用角色先验，不训练
    from role_matrix import BETA, ROLES
    rr = []
    for tid, X, y in feats:
        rp = X[:, :len(ROLES)] @ (BETA - BETA.mean())
        if np.std(rp) > 1e-9:
            rr.append(spearmanr(rp, y).statistic)

    res["A_seed_news_LOO"] = {
        "n_segments": len(data),
        "n_words": int(sum(len(t) for _, t, _ in data)),
        "n_important": int(sum(y.sum() for _, _, y in data)),
        "n_features": int(feats[0][1].shape[1]),
        "folds": rows,
        "mean_rho": round(float(np.mean(valid)), 4),
        "std_rho": round(float(np.std(valid)), 4),
        "role_prior_only_rho": round(float(np.mean(rr)), 4),
        "note": "特征 = 13 角色 one-hot + 5 词性 + IDF/PROPN/NUM/位置/句长",
    }

    # 图 3
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    names = [r["tid"][:8] for r in rows]
    vals = [r["rho"] if r["rho"] is not None else 0 for r in rows]
    ax.bar(range(len(vals)), vals, color="#4C72B0")
    ax.axhline(np.mean(valid), color="crimson", ls="--",
               label="平均 ρ = %.3f" % np.mean(valid))
    ax.axhline(np.mean(rr), color="green", ls=":", label="只用角色先验 ρ = %.3f" % np.mean(rr))
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, fontsize=7)
    ax.set_ylabel("Spearman ρ（预测 vs 真人标注）")
    ax.set_title("词重要性：留一段交叉验证（10 段新闻说明文）")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig03_loo_rho.png"), dpi=150)
    plt.close(fig)


def part_b():
    import verify_wordimp3 as V
    rows = V.build()
    rng = np.random.default_rng(7)
    idx = rng.permutation(len(rows))
    k = max(1, int(len(rows) * 0.2))
    test = [rows[i] for i in idx[:k]]
    train = [rows[i] for i in idx[k:]]

    abl, preds = {}, {}
    for kind in ("onlyTF", "M+IDF+POS", "+TF", "+ENT"):
        Xtr = np.concatenate([V.feat(r, kind) for r in train], 0)
        ytr = np.concatenate([r["y"] for r in train], 0)
        beta = V.ridge(Xtr, ytr)
        rhos, allp, ally = [], [], []
        for r in test:
            p = V.feat(r, kind) @ beta
            allp.append(p); ally.append(r["y"])
            if np.std(p) > 1e-9 and np.std(r["y"]) > 1e-9:
                rhos.append(spearmanr(p, r["y"]).statistic)
        abl[kind] = round(float(np.mean(rhos)), 4) if rhos else None
        preds[kind] = (np.concatenate(allp), np.concatenate(ally))

    # 单项诊断（全 50 段）
    Xall = np.concatenate([r["M"] for r in rows], 0)
    yall = np.concatenate([r["y"] for r in rows], 0)
    bm = V.ridge(Xall, yall)
    diag = {}
    for name, getter in (("成分分(角色)", lambda r: r["M"] @ bm),
                         ("TF 切题", lambda r: r["tf"]),
                         ("IDF 罕见", lambda r: r["idf"]),
                         ("专名", lambda r: r["propn"]),
                         ("数字", lambda r: r["num"])):
        rr = [spearmanr(getter(r), r["y"]).statistic for r in rows
              if np.std(getter(r)) > 1e-9 and np.std(r["y"]) > 1e-9]
        diag[name] = round(float(np.mean(rr)), 4) if rr else None

    res["B_wordimp_holdout"] = {
        "n_segments": len(rows),
        "n_words": int(sum(r["n"] for r in rows)),
        "n_train_segments": len(train), "n_test_segments": len(test),
        "ablation_holdout_rho": abl,
        "single_feature_diag_rho": diag,
        "label_def": "y_i = 1 / 该词在多人排序中的平均名次（未标注词 y=0）",
    }

    # 图 4：预测 vs 真人 + 残差（用 +ENT）
    p, y = preds["+ENT"]
    resid = p - y
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.6))
    axes[0].scatter(y, p, s=6, alpha=0.35, color="#4C72B0")
    axes[0].set_xlabel("真人重要性 y"); axes[0].set_ylabel("模型预测")
    axes[0].set_title("预测 vs 真人（留出段，+ENT 特征）")
    m, b = np.polyfit(y, p, 1)
    xs = np.linspace(y.min(), y.max(), 10)
    axes[0].plot(xs, m * xs + b, color="crimson", lw=1)

    axes[1].hist(resid, bins=60, color="#55A868")
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_xlabel("残差 = 预测 − 真人"); axes[1].set_ylabel("词数")
    axes[1].set_title("残差分布（均值 %.4f，标准差 %.4f）" % (resid.mean(), resid.std()))

    # 按真实重要性分箱的残差均值（看系统性偏差）
    qs = np.quantile(y, np.linspace(0, 1, 11))
    bins = np.digitize(y, qs[1:-1])
    bm_ = [resid[bins == i].mean() if (bins == i).sum() else 0 for i in range(10)]
    axes[2].bar(range(10), bm_, color="#C44E52")
    axes[2].axhline(0, color="k", lw=0.8)
    axes[2].set_xlabel("真人重要性分位（低→高）"); axes[2].set_ylabel("平均残差")
    axes[2].set_title("残差随真实重要性的系统性偏差")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig04_residual.png"), dpi=150)
    plt.close(fig)

    res["B_residual_stats"] = {
        "feature": "+ENT",
        "n": int(len(y)),
        "resid_mean": round(float(resid.mean()), 5),
        "resid_std": round(float(resid.std()), 5),
        "resid_by_decile": [round(float(v), 5) for v in bm_],
        "pred_std": round(float(p.std()), 5), "y_std": round(float(y.std()), 5),
    }

    # 图 5：特征消融 + 单项诊断
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    ks = list(abl.keys()); vs = [abl[k] if abl[k] is not None else 0 for k in ks]
    axes[0].barh(ks, vs, color="#4C72B0")
    for i, v in enumerate(vs):
        axes[0].text(v + 0.005, i, "%.3f" % v, va="center", fontsize=9)
    axes[0].set_xlabel("留出段平均 Spearman ρ")
    axes[0].set_title("特征消融（Word Importance 50 段）")
    ks2 = list(diag.keys()); vs2 = [diag[k] if diag[k] is not None else 0 for k in ks2]
    axes[1].barh(ks2, vs2, color="#8172B2")
    for i, v in enumerate(vs2):
        axes[1].text(v + 0.005, i, "%.3f" % v, va="center", fontsize=9)
    axes[1].set_xlabel("与真人标注的 Spearman ρ")
    axes[1].set_title("单项特征解释力")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig05_feature_ablation.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    part_a()
    part_b()
    os.makedirs(os.path.join(OUT, "metrics"), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "metrics", "m02_wordimp.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))
