# -*- coding: utf-8 -*-
"""用符号场判两个词的关系（与距离无关）。
s_k(i,j) = max(0, -g[i,k] * g[j,k])  → 异号才成立，乘积绝对值即强度，正端为发起方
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
import json, sys
import numpy as np

FIELD = np.load(LPATH("data", "word_fields.npy"))
FMETA = json.load(open(LPATH("data", "word_fields_meta.json"), encoding="utf-8"))
VMETA = json.load(open(LPATH("data", "word_vectors_meta.json"), encoding="utf-8"))
WORDS = {w: i for i, w in enumerate(VMETA["words"])}
RELS = FMETA["relations"]


def relation_of(a, b, topk=3):
    """返回 (关系, 强度, 方向, 双方取值)"""
    ia, ib = WORDS.get(a), WORDS.get(b)
    if ia is None or ib is None:
        return None
    ga, gb = FIELD[ia], FIELD[ib]
    s = np.maximum(0.0, -ga * gb)          # 异号才有值
    order = np.argsort(-s)[:topk]
    out = []
    for k in order:
        if s[k] <= 0.01:
            continue
        d = "→" if ga[k] > 0 else "←"
        out.append((RELS[k], float(s[k]), d, float(ga[k]), float(gb[k])))
    return out


def show(a, b):
    r = relation_of(a, b)
    if r is None:
        print("  %s / %s：词表里没有" % (a, b))
        return
    if not r:
        print("  %-14s ↔ %-14s  无关系" % (a, b))
        return
    for name, s, d, ga, gb in r:
        print("  %-14s %s %-14s  关系 %-4s 强度 %.3f  (g: %+.3f / %+.3f)"
              % (a, d, b, name, s, ga, gb))


if __name__ == "__main__":
    pairs = [("rain", "cancel"), ("rain", "flood"), ("unemployment", "rise"),
             ("fail", "trust"), ("eat", "shit"), ("tax", "protest"),
             ("war", "kill"), ("virus", "death"), ("money", "buy"),
             ("he", "she")]
    print("=== 符号场判关系（与距离无关，纯查表）===")
    for a, b in pairs:
        show(a, b)

    print("\n=== 各关系正负极最强的词 ===")
    for k, name in enumerate(RELS):
        g = FIELD[:, k]
        nz = np.where(np.abs(g) > 1e-6)[0]
        if len(nz) < 5:
            print("  %-4s （无数据）" % name)
            continue
        pos = nz[np.argsort(-g[nz])[:4]]
        neg = nz[np.argsort(g[nz])[:4]]
        print("  %-4s 正: %-38s 负: %s" % (
            name,
            ", ".join(VMETA["words"][i] for i in pos),
            ", ".join(VMETA["words"][i] for i in neg)))
