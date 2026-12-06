# -*- coding: utf-8 -*-
"""
复现实验 01：关系函数 f_k 的留出集评估。

做三件事：
  1) 用与训练完全相同的随机种子（42）重建 train/test 划分，
     加载已保存的 relfn_mlp_sentfeat.npz 权重，在留出集上算
     准确率 / 各类召回 / 混淆矩阵（不重新训练，结果可复现）。
  2) 汇总 disk 上所有关系函数变体保存的 acc。
  3) 输出图：混淆矩阵、各变体准确率对比。

用法：
    python m01_relfn_eval.py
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

# 中文字体（Windows 自带）
for f in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

RELS = ["因果", "目的", "承接", "无关系"]


def main():
    import build_relfn_mlp_sentfeat as M   # 顶层会重建同一划分并打印样本数

    z = np.load(os.path.join(BASE, "data", "relfn_mlp_sentfeat.npz"))
    W1, b1, W2, b2, W3, b3 = (z[k] for k in ("W1", "b1", "W2", "b2", "W3", "b3"))
    saved_acc = float(z["acc"])

    Xt = M.build_X(M.test)
    yt = np.array([v[2] for v in M.test])
    h1 = np.maximum(Xt @ W1 + b1, 0)
    h2 = np.maximum(h1 @ W2 + b2, 0)
    sc = h2 @ W3 + b3
    pred = sc.argmax(1)
    acc = float((pred == yt).mean())

    cm = np.zeros((4, 4), dtype=int)
    for a, b in zip(yt, pred):
        cm[a, b] += 1
    per = {RELS[k]: float((pred[yt == k] == k).mean()) for k in range(4)}
    cnt = {RELS[k]: int((yt == k).sum()) for k in range(4)}
    base = max(cnt.values()) / len(yt)

    # 各变体保存的 acc
    variants = {}
    for f, label in [("relfn_51_strict.npz", "双线性 51d"),
                     ("relfn_51_pred.npz", "双线性 51d(预测画像)"),
                     ("relfn_75_pred.npz", "双线性 75d(预测画像)"),
                     ("relfn_mlp.npz", "MLP 75d"),
                     ("relfn_mlp_wide.npz", "MLP 75d 加宽"),
                     ("relfn_mlp_8cls.npz", "MLP 8类"),
                     ("relfn_mlp_semcls.npz", "MLP 语义7类"),
                     ("relfn_mlp_sentfeat.npz", "MLP 81d+句特征（现用）")]:
        p = os.path.join(BASE, "data", f)
        if not os.path.exists(p):
            continue
        zz = np.load(p, allow_pickle=True)
        if "acc" in zz.files:
            variants[label] = float(zz["acc"])
    try:
        bil = json.load(open(os.path.join(BASE, "data", "relfn_bilinear_results.json"),
                             encoding="utf-8"))
    except Exception:
        bil = {}

    res = {
        "saved_acc_in_npz": saved_acc,
        "recomputed_holdout_acc": round(acc, 4),
        "n_train": len(M.train), "n_test": len(M.test),
        "per_class_recall": {k: round(v, 4) for k, v in per.items()},
        "class_counts": cnt,
        "majority_baseline": round(base, 4),
        "confusion_matrix": cm.tolist(),
        "relations": RELS,
        "variants_acc": variants,
        "bilinear_results_json": bil,
        "vec_dim": int(M.Vec.shape[1]),
        "mlp_shape": "162 -> 128 -> 64 -> 4",
        "n_params": int(W1.size + b1.size + W2.size + b2.size + W3.size + b3.size),
    }
    os.makedirs(os.path.join(OUT, "metrics"), exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "metrics", "m01_relfn.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))

    # ---- 图 1：混淆矩阵 ----
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(RELS); ax.set_yticklabels(RELS)
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    ax.set_title("关系函数 f_k 留出集混淆矩阵\n(MLP 162→128→64→4, acc=%.4f)" % acc)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig01_relfn_confusion.png"), dpi=150)
    plt.close(fig)

    # ---- 图 2：各变体准确率 ----
    names = list(variants.keys())
    vals = [variants[n] for n in names]
    order = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.barh([names[i] for i in order], [vals[i] for i in order], color="#4C72B0")
    ax.axvline(base, color="crimson", ls="--", lw=1.2, label="多数类基线 %.3f" % base)
    for i, idx in enumerate(order):
        ax.text(vals[idx] + 0.004, i, "%.4f" % vals[idx], va="center", fontsize=9)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_xlabel("留出集准确率")
    ax.set_title("关系函数各版本留出准确率（同一数据划分）")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig02_relfn_variants.png"), dpi=150)
    plt.close(fig)
    print("图已保存 fig01 / fig02")


if __name__ == "__main__":
    main()
