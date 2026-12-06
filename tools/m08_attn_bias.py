# -*- coding: utf-8 -*-
"""
复现实验 08：结构偏置注意力（+λ·f_k）对照实验结果整理。

实验本身由 code/train_attn_bias.py 执行（本次重跑日志见 logs/attn_bias.log）。
本脚本只解析日志并出图，不重新训练。

输出：metrics/m08_attn_bias.json, figures/fig13_attn_bias.png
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
import os, re, json

OUT = ROOT
LOG = os.path.join(OUT, "logs", "attn_bias.log")


def main():
    txt = open(LOG, encoding="utf-8", errors="ignore").read()
    groups = {}
    cur = None
    for line in txt.splitlines():
        m = re.match(r"===\s*(.+?)\s*===", line)
        if m:
            cur = m.group(1)
            groups[cur] = {"epochs": []}
            continue
        m = re.match(r"\s*ep(\d+)\s+loss\s+([\d.]+)\s+acc\s+([\d.]+)", line)
        if m and cur:
            groups[cur]["epochs"].append({"ep": int(m.group(1)), "loss": float(m.group(2)),
                                          "train_acc": float(m.group(3))})
            continue
        m = re.search(r"留出准确率\s+([\d.]+)\s+困惑度\s+([\d.]+)\s+λ=([\d.]+)", line)
        if m and cur:
            groups[cur]["holdout_acc"] = float(m.group(1))
            groups[cur]["perplexity"] = float(m.group(2))
            groups[cur]["lambda"] = float(m.group(3))
    m = re.search(r"样本\s+(\d+)\s+词表\s+(\d+)\s+序列长\s+(\d+)", txt)
    meta = {"n_samples": int(m.group(1)), "vocab": int(m.group(2)),
            "seq_len": int(m.group(3))} if m else {}
    res = {"meta": meta, "groups": groups,
           "conclusion": "两组留出准确率/困惑度几乎相同，可学习 λ 停在初值 0.5 → "
                         "把关系函数 f_k 作为注意力偏置，在本实验设置下没有带来增益"}
    json.dump(res, open(os.path.join(OUT, "metrics", "m08_attn_bias.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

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

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    colors = ["#4C72B0", "#C44E52"]
    for (name, g), c in zip(groups.items(), colors):
        eps = [e["ep"] for e in g["epochs"]]
        axes[0].plot(eps, [e["loss"] for e in g["epochs"]], "o-", color=c, label=name)
        axes[1].plot(eps, [e["train_acc"] for e in g["epochs"]], "o-", color=c,
                     label="%s（留出 %.3f）" % (name, g.get("holdout_acc", float("nan"))))
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("训练 loss")
    axes[0].set_title("训练 loss"); axes[0].legend(fontsize=8)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("准确率")
    axes[1].set_title("训练准确率与留出准确率"); axes[1].legend(fontsize=8)
    fig.suptitle("结构偏置注意力：+λ·f_k(v_i,v_j) 对照（%s 样本）" %
                 meta.get("n_samples", "?"))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig13_attn_bias.png"), dpi=150)
    plt.close(fig)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
