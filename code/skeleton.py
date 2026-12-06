# -*- coding: utf-8 -*-
"""
骨架图 v2：把「区间 + 关系」输出成有向图，并生成结构提示词。

节点 = 分句（逻辑单元），带：区间文本 / 中心词 / 词性 / 角色 / 3 维权重 / 位置区间
边   = 区间关系，带：类型 / 置信度 / 依据（连接词 or 函数）

角色映射（依据关系类型 + 位置）：
    因果  前=原因  后=结果
    目的  前=动作  后=目的
    承接  前=先行  后=后续
    条件  前=条件  后=结果
    转折  前=让步  后=转折
    让步  前=让步  后=主句

输出三种形态：
    ① 控制台可读骨架
    ② JSON（给程序用）
    ③ 结构提示词（给 LLM 用）

用法：
    python skeleton.py "She ate a lot, so she felt sick."
    python skeleton.py --prompt "Because the road was closed, the bus was delayed."
    python skeleton.py --json "..."        # 只输出 JSON
    python skeleton.py --compare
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
import numpy as np, sys, json

sys.path.insert(0, CODE_DIR)
from analyze_sentence_mlp import (nlp, token_vec, mlp_scores, LOGIC,
                                  FUNC_WORDS, CONN, LOGIC_ALL)
from relations import split_clauses

LIGHT_V = {"let", "make", "have", "get", "be", "do"}
# 无连接词时，f_k 分数低于此值就不判关系（宁缺毋滥）
FN_THRESH = 1.5
ROLE = {
    "因果": ("原因", "结果"),
    "目的": ("动作", "目的"),
    "承接": ("先行", "后续"),
    "条件": ("条件", "结果"),
    "转折": ("让步", "转折"),
    "让步": ("让步", "主句"),
}


def _prio(doc, ti):
    t = doc[ti]
    if t.pos_ == "VERB" and t.lemma_.lower() not in LIGHT_V:
        pr = 5
    elif t.pos_ in ("NOUN", "PROPN"):
        pr = 4
    elif t.pos_ == "ADJ":
        pr = 3
    elif t.pos_ == "ADV":
        pr = 2
    elif t.pos_ == "VERB":
        pr = 1
    else:
        pr = 0
    return (pr, -ti)


def _find_conn(doc, i1, i2):
    """在两个区间之间找连接词（只认无歧义的关系词）

    不收 to / for / lest / provided 等：to 绝大多数是不定式（want to / going to），
    for 多数是介词，误判会把整个关系分布污染成「目的/因果」。
    """
    STRICT = {
        "因果": {"because", "since", "therefore", "thus", "hence", "consequently", "so"},
        "目的": {"lest"},
        "承接": {"then", "after", "before", "when", "while", "once", "finally", "later"},
        "条件": {"if", "unless", "whether"},
        "转折": {"but", "however", "yet", "whereas", "instead"},
        "让步": {"although", "though", "despite"},
    }
    for ti in range(len(doc)):
        ww = doc[ti].lemma_.lower()
        for name in LOGIC_ALL:
            if ww in STRICT.get(name, ()):
                return name, doc[ti].text
    return None, None


def build(sent, verbose=True):
    doc = nlp(sent)
    toks = [t for t in doc if t.is_alpha and not t.is_space]
    n = len(toks)
    if n == 0:
        return None
    V = np.array([token_vec(t)[0] for t in toks], dtype=np.float32)

    S = np.zeros((n, n, 4), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if i != j:
                S[i, j] = mlp_scores(V[i], V[j])

    idx_of = {t.i: k for k, t in enumerate(toks)}
    spans = split_clauses(doc)

    nodes = []
    for sp in spans:
        ids = [idx_of[i] for i in sp if i in idx_of]
        if not ids:
            continue
        pos = np.array(ids, dtype=np.float64) / max(n - 1, 1)
        W = np.zeros(3, dtype=np.float64)
        for i in ids:
            W += np.maximum(S[i, :, :3], 0.0).sum(0)
        W /= len(ids)
        hd = max(sp, key=lambda ti: _prio(doc, ti))
        ht = toks[idx_of[hd]] if hd in idx_of else toks[ids[0]]
        nodes.append({
            "id": len(nodes),
            "span": " ".join(toks[i].text for i in ids),
            "head": ht.text,
            "head_pos": ht.pos_,
            "w": [round(float(x), 3) for x in W],
            "t_range": [round(float(pos.min()), 3), round(float(pos.max()), 3)],
            "role": None,
            "_doc_ids": sp, "_head_doc": hd,
        })

    # ---------- 边 ----------
    edges = []
    for m in range(len(nodes)):
        for q in range(m + 1, len(nodes)):
            h1, h2 = nodes[m]["_head_doc"], nodes[q]["_head_doc"]
            i1, i2 = idx_of.get(h1), idx_of.get(h2)
            if i1 is None or i2 is None:
                continue
            s12, s21 = S[i1, i2, :3], S[i2, i1, :3]
            k1, v1 = int(np.argmax(s12)), float(np.max(s12))
            k2, v2 = int(np.argmax(s21)), float(np.max(s21))
            if v2 > v1:
                k1, v1 = k2, v2
            conn, conn_w = _find_conn(doc, m, q)
            # 连接词优先（6 类全部保留）
            if conn:
                rtype, src = conn, "连接词"
            else:
                # 没有连接词时，必须 f_k 证据足够强才判关系，否则不连边。
                # 否则三个并列陈述句会被硬判成「因果」，把分布污染掉。
                if v1 < FN_THRESH:
                    continue
                rtype, src = LOGIC[k1], "函数"
            edges.append({"from": m, "to": q, "type": rtype,
                          "score": round(v1, 3),
                          "src": src,
                          "conn": conn_w})

    # ---------- 角色标注 ----------
    for e in edges:
        pair = ROLE.get(e["type"])
        if not pair:
            continue
        if nodes[e["from"]]["role"] is None:
            nodes[e["from"]]["role"] = pair[0]
        nodes[e["to"]]["role"] = pair[1]
    for nd in nodes:
        if nd["role"] is None:
            nd["role"] = "陈述"

    # ---------- 骨架串 ----------
    if len(nodes) == 1 or not edges:
        skel = "单句(%s)" % nodes[0]["head"]
    else:
        parts = []
        for e in edges:
            a, b = nodes[e["from"]], nodes[e["to"]]
            parts.append("%s(%s:%s → %s:%s)" % (e["type"], a["role"], a["head"],
                                               b["role"], b["head"]))
        skel = " ; ".join(parts)

    for nd in nodes:
        nd.pop("_doc_ids", None); nd.pop("_head_doc", None)

    res = {"sentence": sent, "n_tokens": n, "nodes": nodes,
           "edges": edges, "skeleton": skel}

    if verbose:
        print("=" * 80)
        print("句：", sent)
        print("-" * 80)
        print("【节点】")
        print("%-3s %-8s %-28s %-10s %6s %6s %6s" % ("id", "角色", "区间", "中心词", "因果", "目的", "承接"))
        for nd in nodes:
            print("%-3d %-8s %-28s %-10s %6.2f %6.2f %6.2f" % (
                nd["id"], nd["role"], nd["span"][:28], nd["head"],
                nd["w"][0], nd["w"][1], nd["w"][2]))
        print("-" * 80)
        print("【边】")
        for e in edges:
            print("   I%d → I%d  %-4s  s=%.3f  [%s%s]" % (
                e["from"], e["to"], e["type"], e["score"], e["src"],
                (":" + e["conn"]) if e["conn"] else ""))
        print("-" * 80)
        print("【骨架】", skel)
        print("-" * 80)
        print("【结构提示词】")
        print(to_prompt(res))
    return res


def to_prompt(r):
    lines = ["句子：%s" % r["sentence"], "逻辑骨架：%s" % r["skeleton"], "", "结构："]
    for nd in r["nodes"]:
        lines.append("  [%s] %s  —— 中心词「%s」(%s)，权重 因果%.1f/目的%.1f/承接%.1f" % (
            nd["role"], nd["span"], nd["head"], nd["head_pos"],
            nd["w"][0], nd["w"][1], nd["w"][2]))
    if r["edges"]:
        lines.append("")
        lines.append("关系：")
        for e in r["edges"]:
            lines.append("  [%s] → [%s]：%s（置信 %.2f，依据 %s%s）" % (
                r["nodes"][e["from"]]["role"], r["nodes"][e["to"]]["role"],
                e["type"], e["score"], e["src"],
                (":" + e["conn"]) if e["conn"] else ""))
    return "\n".join(lines)


CASES = {
    "因果": ["She ate a lot, so she felt sick.",
             "Because the road was closed, the bus was delayed."],
    "转折": ["Although it was raining, we went out.",
             "He worked hard but failed."],
    "承接": ["She smiled, then left the room.",
             "After the rain stopped, we went for a walk."],
    "条件": ["If you study hard, you will pass the exam."],
}

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--compare":
        for name, sents in CASES.items():
            print("### %s" % name)
            for s in sents:
                r = build(s, verbose=False)
                print("   %-50s %s" % (s[:48], r["skeleton"]))
            print()
    elif args and args[0] == "--json":
        print(json.dumps(build(" ".join(args[1:]), verbose=False),
                         ensure_ascii=False, indent=2))
    elif args and args[0] == "--prompt":
        print(to_prompt(build(" ".join(args[1:]), verbose=False)))
    elif args:
        build(" ".join(args))
    else:
        build("She ate a lot, so she felt sick.")
