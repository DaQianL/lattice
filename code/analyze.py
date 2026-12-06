# -*- coding: utf-8 -*-
"""关系分析器：一句话 -> 带类型的边表。
三级判定：① 规则直判（依存标签 / 连接词）② 24 函数打分 ③ 阈值拒绝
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
import json, math
import numpy as np
import spacy
from relations import (RelationScorer, PHRASE_NAMES, LOGIC_NAMES, CONNECTIVES,
                       CAUSE_SIDE, DEP2PHRASE, split_clauses, connective_of,
                       jaccard_content, span_vec)

VEC = np.load(LPATH("data", "word_vectors.npy"))
META = json.load(open(LPATH("data", "word_vectors_meta.json"), encoding="utf-8"))
WORDS = {w: i for i, w in enumerate(META["words"])}
DIMS = META["dims"]
SC = RelationScorer(LPATH("data", "priors.json"))

TH_PHRASE = 0.35
TH_LOGIC = 0.35
MAX_EDGES_PER_NODE = 4


def vec_of(t):
    """词的 37 维；查不到就用词性/形态临时拼一个（保证不崩）"""
    k = t.lemma_.lower()
    if k in WORDS:
        return VEC[WORDS[k]]
    # 兜底：按 spaCy 的 pos / morph 现场拼
    from relations import PHRASE_RULES  # noqa
    v = np.zeros(37, dtype=np.float32)
    pmap = {"NOUN": 0, "PROPN": 0, "VERB": 1, "ADJ": 2, "ADV": 3,
            "ADP": 4, "CCONJ": 4, "SCONJ": 4, "NUM": 5, "DET": 5,
            "PRON": 6, "PART": 7, "AUX": 7, "INTJ": 7, "X": 7}
    v[18 + pmap.get(t.pos_, 7)] = 1 / 3
    v[26] = 1 / 3
    if t.pos_ == "VERB":
        v[17] = 1 / 3
    return v / max(v.sum(), 1e-9)


def analyze(doc, verbose=True):
    toks = [t for t in doc if t.is_alpha]
    idx_map = {t.i: k for k, t in enumerate(toks)}      # doc.i -> 紧凑序号
    M = np.array([vec_of(t) for t in toks])
    spans = split_clauses(doc)
    clause_of = {}
    for ci, sp in enumerate(spans):
        for i in sp:
            if i in idx_map:
                clause_of[idx_map[i]] = ci
    def _hkey(i):
        p = doc[i].pos_
        pr = 3 if p == "VERB" else 2 if p == "AUX" else 1 if p == "ADJ" else 0
        return (pr, -i)
    heads = []
    for sp in spans:
        h = max(sp, key=_hkey)
        if doc[h].pos_ == "AUX":                      # 系表句：取表语当中心
            for c in doc[h].children:
                if c.dep_ in ("acomp", "attr", "oprd") and c.i in sp:
                    h = c.i
                    break
        heads.append(h)

    edges = []

    # ---------- ① 句内：词 × 词 ----------
    intra = {}
    for i in range(len(toks)):
        ci = clause_of.get(i)
        if ci is None:
            continue
        for j in range(i + 1, min(len(toks), i + 9)):
            if clause_of.get(j) != ci:
                continue
            ti, tj = toks[i], toks[j]
            # 规则直判：依存弧
            typ, src = None, "规则"
            if ti.head == tj:
                typ = DEP2PHRASE.get(ti.dep_)
            elif tj.head == ti:
                typ = DEP2PHRASE.get(tj.dep_)
            has_dep = (ti.head == tj) or (tj.head == ti)
            if typ:
                s, conf = 1.0, 1.0
            else:
                FUNC = ("ADP", "CCONJ", "SCONJ", "DET", "PART", "AUX", "PUNCT")
                if ti.pos_ in FUNC or tj.pos_ in FUNC:
                    continue
                sc = SC.score_phrase(M[i], M[j], i, j, has_dep)
                best = max(sc, key=sc.get)
                second = sorted(sc.values(), reverse=True)[1]
                s, conf = sc[best], sc[best] - second
                if s < TH_PHRASE:
                    continue
                typ, src = best, "打分"
            e = {"h": ti.text, "t": tj.text, "type": typ, "s": round(s, 3),
                 "conf": round(conf, 3), "dir": "→", "src": src, "level": "词"}
            edges.append(e)
            intra.setdefault(i, []).append(len(edges) - 1)
            intra.setdefault(j, []).append(len(edges) - 1)

    # 每个词最多保留 4 条（按强度）
    keep = set()
    for node, es in intra.items():
        for ei in sorted(es, key=lambda x: -edges[x]["s"])[:MAX_EDGES_PER_NODE]:
            keep.add(ei)
    edges = [e for k, e in enumerate(edges) if k in keep]

    # ---------- ② 跨分句：分句 × 分句 ----------
    for c1 in range(len(spans)):
        for c2 in range(c1 + 1, len(spans)):
            s1, s2 = spans[c1], spans[c2]
            conn1 = connective_of(doc, s1)
            conn2 = connective_of(doc, s2)
            conn_hit = {}
            for name, _w in conn1 + conn2:
                conn_hit[name] = 1.0
            dist = abs(heads[c1] - heads[c2])
            shared = jaccard_content(doc, s1, s2)
            v1 = span_vec(M, [idx_map[i] for i in s1 if i in idx_map])
            v2 = span_vec(M, [idx_map[i] for i in s2 if i in idx_map])

            # 规则直判：有连接词且唯一
            rule_typ = None
            if len(conn_hit) == 1:
                rule_typ = list(conn_hit)[0]

            sc = SC.score_logic(v1, v2, dist, conn_hit, shared)
            best = max(sc, key=sc.get)
            second = sorted(sc.values(), reverse=True)[1]

            if rule_typ:
                typ, s, conf, src = rule_typ, max(sc[rule_typ], 0.9), 1.0, "规则"
            else:
                if sc[best] < TH_LOGIC:
                    continue
                typ, s, conf, src = best, sc[best], sc[best] - second, "打分"

            # 方向：原因/条件侧 -> 结果侧
            h1 = doc[heads[c1]].lemma_.lower()
            h2 = doc[heads[c2]].lemma_.lower()
            cw1 = {w for _n, w in conn1}
            d = "→" if (cw1 & CAUSE_SIDE) else ("←" if ({w for _n, w in conn2} & CAUSE_SIDE) else "→")

            edges.append({"h": doc[heads[c1]].text, "t": doc[heads[c2]].text,
                          "type": typ, "s": round(s, 3), "conf": round(conf, 3),
                          "dir": d, "src": src, "level": "分句"})

    return edges


def show(sent, nlp):
    doc = nlp(sent)
    spans = split_clauses(doc)
    print("=" * 74)
    print(sent)
    print("  分句:", [" ".join(doc[i].text for i in sp) for sp in spans])
    edges = analyze(doc)
    if not edges:
        print("  （无关系边）")
        return
    print("  %-14s %-14s %-8s %6s %6s %4s %s" % ("头", "尾", "关系", "强度", "conf", "向", "来源"))
    for e in sorted(edges, key=lambda x: -x["s"]):
        print("  %-14s %-14s %-8s %6.3f %6.3f %4s %s/%s" % (
            e["h"], e["t"], e["type"], e["s"], e["conf"], e["dir"], e["src"], e["level"]))


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_md")
    SENTS = [
        "The government announced a new tax policy yesterday because unemployment rose.",
        "He said that the plan would fail.",
        "It rained, so we stayed home.",
        "Although he was tired, he kept working.",
        "She bought a red car and drove it home.",
        "The committee rejected the proposal, however the mayor supported it.",
    ]
    for s in SENTS:
        show(s, nlp)
    print("=" * 74)
