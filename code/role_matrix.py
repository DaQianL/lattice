# -*- coding: utf-8 -*-
"""
验证核心假设：角色矩阵能否预测信息权重？

若成立，则「位置 → 角色 → 信息量」这条链是通的，骨架函数就有定义。
若不成，说明角色这一层还不够，得换角色集或加先验。

做法：
  ① 把 spaCy 依存标签归并成 R 个结构角色，构造 M (n×R)
  ② 用角色信息量先验 β 算出 w_role = M @ β
  ③ 与 TextRank 实测权重 w_real 比 Spearman 相关
  ④ 对照：用「位置」直接预测权重（t 与 w 的相关），作为基线

用法：
  python role_matrix.py
  python role_matrix.py "She ate a lot, so she felt sick."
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
from analyze_sentence_mlp import nlp, analyze
from scipy.stats import spearmanr

# ---------- 依存标签 → 结构角色 ----------
DEP2ROLE = {
    "nsubj": "SUBJ", "nsubjpass": "SUBJ", "csubj": "SUBJ",
    "ROOT": "PRED", "ccomp": "PRED", "xcomp": "PRED",
    "obj": "OBJ", "dobj": "OBJ", "iobj": "OBJ", "attr": "OBJ", "oprd": "OBJ",
    "pobj": "OBJ", "dative": "OBJ",
    "amod": "MOD", "nmod": "MOD", "nmod:poss": "MOD", "poss": "MOD",
    "nummod": "MOD", "quantmod": "MOD", "compound": "MOD",
    "advmod": "ADV", "advcl": "ADV", "npadvmod": "ADV", "neg": "ADV", "prt": "ADV",
    "acomp": "COMP", "prep": "PREP", "case": "PREP",
    "aux": "AUX", "auxpass": "AUX", "cop": "AUX",
    "cc": "CONN", "mark": "CONN", "conj": "CONN",
    "det": "DET", "predet": "DET",
    "acl": "CLAUSE", "acl:relcl": "CLAUSE", "relcl": "CLAUSE",
    "expl": "SUBJ", "agent": "SUBJ",
    "punct": "PUNCT", "dep": "OTHER", "intj": "OTHER", "meta": "OTHER",
}
ROLES = ["SUBJ", "PRED", "OBJ", "COMP", "ADV", "MOD", "CLAUSE", "CONN", "PREP", "AUX", "DET", "PUNCT", "OTHER"]
RI = {r: i for i, r in enumerate(ROLES)}

# 角色信息量先验 β（手工，先验证形状对不对，不做拟合）
BETA = np.array([
    1.00,   # SUBJ   主语：核心参与者
    1.00,   # PRED   谓语：核心事件
    0.90,   # OBJ    宾语/表语：核心对象
    0.70,   # COMP   补语
    0.55,   # ADV    状语
    0.45,   # MOD    定语
    0.65,   # CLAUSE 从句
    0.20,   # CONN   连接词
    0.10,   # PREP   介词
    0.10,   # AUX    助动词
    0.05,   # DET    限定词
    0.00,   # PUNCT  标点
    0.20,   # OTHER
])


def role_matrix(sent):
    doc = nlp(sent)
    toks = [t for t in doc if t.is_alpha and not t.is_space]
    n = len(toks)
    M = np.zeros((n, len(ROLES)), dtype=np.float32)
    deps = []
    for i, t in enumerate(toks):
        r = DEP2ROLE.get(t.dep_, "OTHER")
        M[i, RI[r]] = 1.0
        deps.append(t.dep_)
    return toks, M, deps


def check(sent, verbose=True):
    toks, M, deps = role_matrix(sent)
    n = len(toks)
    r = analyze(sent, verbose=False)
    if r is None:
        return None
    w_real = np.asarray(r["weights"], dtype=np.float64)
    if len(w_real) != n:
        return None

    w_role = M @ BETA
    t = np.linspace(0, 1, n)
    rho_role = spearmanr(w_role, w_real).statistic if n > 2 else float("nan")
    rho_pos = spearmanr(t, w_real).statistic if n > 2 else float("nan")

    if verbose:
        print("=" * 82)
        print("句：", sent)
        print("-" * 82)
        print("%-4s %-12s %-9s %8s %8s" % ("i", "词", "依存/角色", "β角色", "TextRank"))
        for i in np.argsort(-w_real):
            print("%-4d %-12s %-9s %8.3f %8.4f" % (
                i, toks[i].text, deps[i] + "/" + ROLES[int(np.argmax(M[i]))],
                w_role[i], w_real[i]))
        print("-" * 82)
        print("  ρ(角色 → 权重) = %+.3f       ρ(位置 → 权重) = %+.3f" % (rho_role, rho_pos))
    return rho_role, rho_pos, M, w_role, w_real


DEMO = [
    "She ate a lot, so she felt sick.",
    "Because the road was closed, the bus was delayed.",
    "Although it was raining, we went out.",
    "He worked hard but failed.",
    "The company fired him, so he sued them.",
    "The government announced a new tax policy yesterday.",
    "The man who came here is my brother.",
    "If you study hard, you will pass the exam.",
    "The dog barked at the stranger.",
    "After the rain stopped, we went for a walk.",
]

if __name__ == "__main__":
    if len(sys.argv) > 1:
        check(" ".join(sys.argv[1:]))
    else:
        rr, rp = [], []
        for s in DEMO:
            out = check(s)
            if out:
                rr.append(out[0]); rp.append(out[1])
                print()
        print("=" * 82)
        print("汇总 %d 句：" % len(rr))
        print("  角色矩阵 → 权重   平均 ρ = %+.3f" % np.mean(rr))
        print("  位置     → 权重   平均 ρ = %+.3f" % np.mean(rp))
        print("  角色胜出 %d 句 / 位置胜出 %d 句" % (
            sum(1 for a, b in zip(rr, rp) if a > b),
            sum(1 for a, b in zip(rr, rp) if b > a)))
