# -*- coding: utf-8 -*-
"""
复现实验 05：骨架演化（回复前后骨架变化）可学性检验。

任务：给定前一句的骨架+语义特征（54 维），预测后一句的主关系类型（7 类）。
模型：54 → 64 → 7，numpy 手写 MLP，5 折交叉验证，与「永远猜最常见类」基线对比。

数据集：
  data/skel_pairs.npz       维基段落内相邻句
  data/skel_pairs_chat.npz  电影对白相邻句

结论（本次重跑）：两个数据集的准确率都不高于多数类基线 → 前句结构特征
预测不了后句关系类型。详见 metrics/m05_skeleton_evo.json。

输出：metrics/m05_skeleton_evo.json, figures/fig09_skeleton_evo.png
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
import os, sys, json, collections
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

import train_skeleton_mlp as T

SETS = [("维基相邻句", os.path.join(BASE, "data", "skel_pairs.npz")),
        ("电影对白相邻句", os.path.join(BASE, "data", "skel_pairs_chat.npz"))]


def run(path):
    z = np.load(path, allow_pickle=True)
    X, Y = z["X"], z["Y"]
    TYPES = [str(t) for t in z["types"]]
    n_cls = len(TYPES)
    c = collections.Counter(Y.tolist())
    dist = {TYPES[i]: int(c[i]) for i in range(n_cls) if c[i]}
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    top = c.most_common(1)[0][0]
    base_acc = c[top] / len(Y)

    rng = np.random.default_rng(7)
    idx = rng.permutation(len(Y))
    folds = np.array_split(idx, 5)
    accs, f1s = [], []
    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        net = T.MLPClf(X.shape[1], 64, n_cls, seed=k)
        net.train(Xn[tr], Y[tr], n_cls, epochs=100, seed=k)
        pred = net.predict(Xn[te])
        accs.append(float((pred == Y[te]).mean()))
        f1s.append(T.macro_f1(Y[te], pred, n_cls))
    return {
        "n_samples": int(X.shape[0]), "n_features": int(X.shape[1]),
        "n_classes_present": len(dist), "label_distribution": dist,
        "majority_class": TYPES[top], "majority_baseline_acc": round(base_acc, 4),
        "fold_acc": [round(a, 4) for a in accs],
        "mean_acc": round(float(np.mean(accs)), 4),
        "std_acc": round(float(np.std(accs)), 4),
        "mean_macro_f1": round(float(np.mean(f1s)), 4),
        "lift_vs_baseline": round(float(np.mean(accs)) - base_acc, 4),
    }


def main():
    res = {}
    for name, p in SETS:
        if not os.path.exists(p):
            res[name] = {"error": "缺失 %s" % p}
            continue
        print("跑 %s …" % name, flush=True)
        res[name] = run(p)
        print("   ", json.dumps(res[name], ensure_ascii=False), flush=True)

    json.dump(res, open(os.path.join(OUT, "metrics", "m05_skeleton_evo.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    ok = [(n, v) for n, v in res.items() if "mean_acc" in v]
    if ok:
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
        x = np.arange(len(ok)); w = 0.35
        axes[0].bar(x - w / 2, [v["mean_acc"] for _, v in ok], w, label="MLP 5 折平均准确率",
                    color="#4C72B0")
        axes[0].bar(x + w / 2, [v["majority_baseline_acc"] for _, v in ok], w,
                    label="多数类基线", color="#C44E52")
        for i, (_, v) in enumerate(ok):
            axes[0].text(i - w / 2, v["mean_acc"] + 0.01, "%.3f" % v["mean_acc"],
                         ha="center", fontsize=9)
            axes[0].text(i + w / 2, v["majority_baseline_acc"] + 0.01,
                         "%.3f" % v["majority_baseline_acc"], ha="center", fontsize=9)
        axes[0].set_xticks(x); axes[0].set_xticklabels([n for n, _ in ok])
        axes[0].set_ylabel("准确率"); axes[0].set_title("骨架演化：能否从上前句预测后句关系")
        axes[0].legend(fontsize=8)

        for i, (n, v) in enumerate(ok):
            axes[1].bar(i, v["mean_macro_f1"], 0.5, color="#8172B2")
            axes[1].text(i, v["mean_macro_f1"] + 0.01, "%.3f" % v["mean_macro_f1"],
                         ha="center", fontsize=9)
        axes[1].set_xticks(range(len(ok))); axes[1].set_xticklabels([n for n, _ in ok])
        axes[1].set_ylabel("macro F1"); axes[1].set_title("macro F1（类别极不平衡）")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "figures", "fig09_skeleton_evo.png"), dpi=150)
        plt.close(fig)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
