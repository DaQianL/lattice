# -*- coding: utf-8 -*-
"""
复现实验 09：关系函数 MLP 的训练曲线（loss / 留出准确率 随 epoch）。

用与 build_relfn_mlp_sentfeat.py 完全相同的数据划分与超参（40 epoch, lr=0.002,
batch 512, Adam, 类别稀释 + IDF 样本权重）在内存中重训一遍，
**不覆盖**已保存的 relfn_mlp_sentfeat.npz，只为拿到逐 epoch 曲线。

输出：metrics/m09_train_curve.json, figures/fig14_train_curve.png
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
import os, sys, json, time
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

EPOCHS = 40


def main():
    import build_relfn_mlp_sentfeat as M
    tr = M.train
    X = M.build_X(tr)
    y = np.array([v[2] for v in tr])
    cnt = np.array([len(M.train_pos[M.RELS[v[2]]]) if v[2] < 3 else len(M.neg_train)
                    for v in tr], dtype=float)
    cw = (cnt.max() / cnt) ** 0.5
    sw = np.array([M.idf_w(a, b) for a, b, _ in tr], dtype=np.float32) * cw.astype(np.float32)
    sw = np.clip(sw, 0.05, 5.0)

    Xt = M.build_X(M.test)
    yt = np.array([v[2] for v in M.test])

    net = M.MLP(h1=128, h2=64, seed=42)
    t = 0
    hist = []
    t0 = time.time()
    for ep in range(EPOCHS):
        idx = np.random.permutation(len(tr))
        loss = 0.0
        for s in range(0, len(tr), 512):
            j = idx[s:s + 512]
            t += 1
            loss += net.step(X[j], y[j], sw[j], 0.002, t)
        sc = net.forward(Xt)
        pred = sc.argmax(1)
        acc = float((pred == yt).mean())
        tr_acc = float((net.forward(X[:20000]).argmax(1) == y[:20000]).mean())
        hist.append({"ep": ep + 1, "train_loss": round(loss, 2),
                     "train_acc": round(tr_acc, 4), "holdout_acc": round(acc, 4)})
        if (ep + 1) % 5 == 0:
            print("ep%2d loss %.0f  留出 acc %.4f  %.0fs" % (ep + 1, loss, acc,
                                                             time.time() - t0), flush=True)

    per = {}
    for k, r in enumerate(M.RELS):
        m = yt == k
        per[r] = round(float((pred[m] == k).mean()), 4) if m.sum() else None
    res = {"epochs": EPOCHS, "history": hist,
           "final_holdout_acc": hist[-1]["holdout_acc"],
           "saved_model_acc": float(np.load(os.path.join(BASE, "data",
                                                         "relfn_mlp_sentfeat.npz"))["acc"]),
           "per_class_recall": per, "n_train": len(tr), "n_test": len(M.test),
           "train_seconds": round(time.time() - t0, 1),
           "note": "重训不覆盖磁盘权重；与已保存模型的差异来自训练过程中的随机数消耗顺序"}
    json.dump(res, open(os.path.join(OUT, "metrics", "m09_train_curve.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    eps = [h["ep"] for h in hist]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    axes[0].plot(eps, [h["train_loss"] for h in hist], color="#4C72B0")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("训练 loss（加权交叉熵）")
    axes[0].set_title("关系函数训练 loss")
    axes[1].plot(eps, [h["train_acc"] for h in hist], color="#55A868", label="训练（前 2 万样本）")
    axes[1].plot(eps, [h["holdout_acc"] for h in hist], color="#C44E52", label="留出集")
    axes[1].axhline(res["saved_model_acc"], color="gray", ls="--", lw=1,
                    label="已保存模型 acc %.4f" % res["saved_model_acc"])
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("准确率")
    axes[1].set_title("准确率曲线（留出整词 20%）"); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig14_train_curve.png"), dpi=150)
    plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k != "history"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
