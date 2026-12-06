# -*- coding: utf-8 -*-
"""
复现实验 07：词库级权重库（v1~v4）的诊断 —— 为什么被判为不可用。

背景：曾设想把「词 → 三类逻辑权重」预先算成词库级常量（与句子无关），
v1~v4 四个版本都算过。v4 用 MLP 关系函数重算，结果与 v3 的排序相关接近 0，
且池化值呈重尾分布，功能词被极化。结论：词库级权重不成立，成品改用
「句子级规则权重」（角色先验 × 词频修正 × 代词降权）。

本脚本：
  · 读 data/word_weights_v3.npy / v4.npy / word_vectors_meta.json
  · 复算 v3 vs v4 在前 3000 高频词上的排序相关（log 里记录为 0.002/0.044/0.001）
  · 统计池化值的重尾程度（max/median、分位数）
  · 抽查 12 个词的三类占比（log 里有记录，这里重算核对）
  · 出图：v3 vs v4 散点（对数轴）+ v4 池化值分布

输出：metrics/m07_weight_library.json, figures/fig11_weight_library.png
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

RELS = ["因果", "目的", "承接"]


def main():
    meta = json.load(open(os.path.join(BASE, "data", "word_vectors_meta.json"), encoding="utf-8"))
    WORDS = meta["words"]; freqs = np.array(meta["freqs"])
    W = {w: i for i, w in enumerate(WORDS)}
    v3 = np.load(os.path.join(BASE, "data", "word_weights_v3.npy"))
    v4 = np.load(os.path.join(BASE, "data", "word_weights_v4.npy"))

    top = np.argsort(-freqs)[:3000]
    corr = []
    for k in range(3):
        r4 = np.argsort(-v4[top, k]); r3 = np.argsort(-v3[top, k])
        corr.append(float(np.corrcoef(r4, r3)[0, 1]))

    # 重尾统计
    def tail(a):
        a = a[a > 0]
        return {"n_nonzero": int(a.size),
                "median": float(np.median(a)), "p90": float(np.percentile(a, 90)),
                "p99": float(np.percentile(a, 99)), "max": float(a.max()),
                "max_over_median": float(a.max() / max(np.median(a), 1e-9))}
    tail_v4 = {RELS[k]: tail(v4[:, k]) for k in range(3)}

    # 抽查词
    probe = ["he", "yesterday", "say", "money", "rain", "flood", "because",
             "government", "work", "sick", "dog", "book"]
    rows = []
    for w in probe:
        if w not in W:
            continue
        i = W[w]
        s4 = v4[i].sum() + 1e-9
        s3 = v3[i].sum() + 1e-9
        rows.append({"word": w, "freq": int(freqs[i]),
                     "v4_raw": [round(float(x), 2) for x in v4[i]],
                     "v4_share": [round(float(x), 4) for x in v4[i] / s4],
                     "v3_share": [round(float(x), 4) for x in v3[i] / s3]})

    # 功能词极化：功能词与非功能词的池化量级对比
    FUNC = set("the a an be is are was were been being have has had do does did of in on at to for from with by and or but if then than that this these those it its he she they we you i me him her them us my your our their his as not no so there here what which who whom whose when where why how all some any each every one two more most other another such only very can will would should could may might must shall".split())
    isf = np.array([w in FUNC for w in WORDS])
    pol = {
        "n_func": int(isf.sum()),
        "func_median_total": float(np.median(v4[isf].sum(1))),
        "nonfunc_median_total": float(np.median(v4[~isf].sum(1))),
    }

    res = {"n_vocab": len(WORDS), "vec_dim": 81,
           "v3_vs_v4_rank_corr_top3000": [round(c, 4) for c in corr],
           "v4_tail_stats": tail_v4, "probe_words": rows, "funcword_polarization": pol,
           "verdict": "词库级权重与句子无关，v3/v4 排序几乎不相关，池化值重尾 → 弃用"}
    json.dump(res, open(os.path.join(OUT, "metrics", "m07_weight_library.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2))
    for k, c in zip(range(3), ["#C44E52", "#55A868", "#4C72B0"]):
        axes[0].scatter(v3[top, k] + 1, v4[top, k] + 1, s=4, alpha=0.3, color=c, label=RELS[k])
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("v3 池化值（双线性 75d）")
    axes[0].set_ylabel("v4 池化值（MLP 81d）")
    axes[0].set_title("v3 vs v4（前 3000 高频词）\n排序相关 %s" % str([round(c, 3) for c in corr]))
    axes[0].legend(fontsize=8)

    for k, c in zip(range(3), ["#C44E52", "#55A868", "#4C72B0"]):
        a = v4[:, k]; a = a[a > 0]
        axes[1].hist(np.log10(a), bins=60, alpha=0.55, color=c, label=RELS[k])
    axes[1].set_xlabel("log10(v4 池化值)"); axes[1].set_ylabel("词数")
    axes[1].set_title("v4 池化值分布（重尾）")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig11_weight_library.png"), dpi=150)
    plt.close(fig)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
