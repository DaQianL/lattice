# -*- coding: utf-8 -*-
"""
验证：位置本身对权重有没有稳定影响？
做法：把若干句子的 (t_i, w_k) 样本点全部叠在一起（句内先归一化消除尺度差），
按 t 分箱看均值与离散度。如果位置有规律，曲线应稳定；否则各箱均值接近且方差大。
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
import numpy as np, sys
sys.path.insert(0, CODE_DIR)
from weight_curve import sent_multi_weights
from analyze_sentence_mlp import DEMO, LOGIC

SENTS = DEMO
NB = 10
acc = {k: [[] for _ in range(NB)] for k in range(3)}
tot = {k: [[] for _ in range(NB)] for k in range(3)}

for s in SENTS:
    toks, Wk, S = sent_multi_weights(s)
    if toks is None or len(toks) < 3:
        continue
    n = len(toks)
    t = np.linspace(0.0, 1.0, n)
    tot_w = Wk.sum(1)
    tot_w = tot_w / (tot_w.max() + 1e-9)
    for i in range(n):
        b = min(int(t[i] * NB), NB - 1)
        for k in range(3):
            col = Wk[:, k]
            if col.max() > 1e-6:
                acc[k][b].append(col[i] / col.max())   # 句内按类归一
            tot[k][b].append(tot_w[i])

print("句数 =", len(SENTS))
print("\n【各类权重按位置分箱的均值 ± 标准差】（句内归一化到 0~1）")
print("%-8s %-22s %-22s %-22s" % ("位置区间", "因果", "目的", "承接"))
for b in range(NB):
    cells = []
    for k in range(3):
        v = acc[k][b]
        if len(v) < 2:
            cells.append("  --  ")
        else:
            cells.append("%.3f±%.3f" % (np.mean(v), np.std(v)))
    print("%-8s %-22s %-22s %-22s" % ("%.1f-%.1f" % (b / NB, (b + 1) / NB), *cells))

print("\n【总权重按位置分箱】")
for b in range(NB):
    v = tot[0][b]
    if len(v) >= 2:
        print("  %.1f-%.1f   %.3f±%.3f  (n=%d)" % (
            b / NB, (b + 1) / NB, np.mean(v), np.std(v), len(v)))

# 位置与权重的相关性（Spearman 近似用秩相关）
from numpy import corrcoef
print("\n【位置 t 与权重的相关系数】")
for k in range(3):
    ts, ws = [], []
    for b in range(NB):
        for v in acc[k][b]:
            ts.append((b + 0.5) / NB); ws.append(v)
    if len(ts) > 3:
        print("  %-4s r = %+.3f" % (LOGIC[k], float(corrcoef(ts, ws)[0, 1])))
ts, ws = [], []
for b in range(NB):
    for v in tot[0][b]:
        ts.append((b + 0.5) / NB); ws.append(v)
print("  总   r = %+.3f" % float(corrcoef(ts, ws)[0, 1]))
