# -*- coding: utf-8 -*-
"""
复现实验 04：骨架提取的客观评测（连接词一致性）+ 三个历史消融。

【为什么自建评测】
开发过程中报告过「维基样本骨架可用率 31% → 77% → 83%」，但当时的评测脚本与
评测集没有落盘，无法复现。本脚本重建一个可复现的客观评测：

  评测集 A（有连接词）：维基语料中随机抽取、句长 8~25 词、
    恰好含 1 个无歧义连接词（skeleton.STRICT 表）的句子。
    金标准 = 该连接词所属关系类型。
  评测集 B（无连接词）：同样抽取但不含任何连接词的句子，
    用来衡量「没有连接词时是否强行连边」（污染率）。

【指标】
  关系命中：骨架里存在一条 type == 金标准 的边
  分句正确：nodes 数 == 2（连接词两侧各一段）
  骨架可用：关系命中 且 分句正确
  污染率（B 集）：无连接词却被判出关系的句子比例

【消融】
  full   当前实现（分句 v2 + 严格连接词表 + FN_THRESH=1.5）
  loose  连接词表放宽（把 to/for/provided/while 等歧义词也算连接词）
  comma  分句退回「按逗号切」的早期做法
  nothr  去掉 FN_THRESH（无连接词也强行用 f_k 连边）

输出：metrics/m04_skeleton.json, figures/fig08_skeleton_eval.png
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
import os, sys, re, json, random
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

import skeleton as SK
from relations import split_clauses as split_v2

STRICT = {
    "因果": {"because", "since", "therefore", "thus", "hence", "consequently", "so"},
    "目的": {"lest"},
    "承接": {"then", "after", "before", "when", "while", "once", "finally", "later"},
    "条件": {"if", "unless", "whether"},
    "转折": {"but", "however", "yet", "whereas", "instead"},
    "让步": {"although", "though", "despite"},
}
LOOSE_EXTRA = {
    "因果": {"for", "as", "due"},
    "目的": {"to", "for"},
    "承接": {"as", "soon", "until", "till"},
    "条件": {"provided", "supposing", "once"},
    "转折": {"still", "though"},
    "让步": {"while", "albeit", "notwithstanding"},
}
ALL_STRICT = set().union(*STRICT.values())
ALL_LOOSE = ALL_STRICT | set().union(*LOOSE_EXTRA.values())

SRC = os.path.join(BASE, "data", "corpus2", "1_wiki_big.txt")
N_A, N_B = 200, 200


def split_sents(line):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]


def collect():
    lines = []
    with open(SRC, encoding="utf-8", errors="ignore") as f:
        for i, l in enumerate(f):
            if i > 60000:
                break
            l = l.strip().replace("@-@", "-")
            if not l or l.startswith("="):
                continue
            lines.append(l)
    A, B = [], []
    rnd = random.Random(2026)
    rnd.shuffle(lines)
    for l in lines:
        for s in split_sents(l):
            w = s.split()
            if not (8 <= len(w) <= 25) or not s[0].isalpha():
                continue
            low = [re.sub(r"[^a-z]", "", x.lower()) for x in w]
            hits = [x for x in low if x in ALL_STRICT]
            if len(hits) == 1 and hits[0] != low[-1]:
                gt = [k for k, v in STRICT.items() if hits[0] in v][0]
                if len(A) < N_A:
                    A.append((s, gt, hits[0]))
            elif not any(x in ALL_LOOSE for x in low):
                if len(B) < N_B:
                    B.append((s, None, None))
        if len(A) >= N_A and len(B) >= N_B:
            break
    return A, B


def strict_subset(A):
    """A2 子集：连接词在依存上确实引导从句/并列（dep_ 为 mark / cc，
    或者是 advcl 的引导词）。排除「before the events」「later interspersed」
    这类把连接词当介词/副词用的句子 —— 它们的金标准本身不成立。"""
    from analyze_sentence_mlp import nlp
    out = []
    for s, gt, cw in A:
        doc = nlp(s)
        ok = False
        for t in doc:
            if t.lemma_.lower() != cw:
                continue
            if t.dep_ in ("mark", "cc"):
                ok = True
            elif t.dep_ == "advmod" and t.head.dep_ in ("advcl", "conj", "parataxis"):
                ok = True
            elif t.dep_ in ("advcl", "conj", "parataxis"):
                ok = True
        if ok:
            out.append((s, gt, cw))
    return out


def split_comma(doc):
    """早期做法：逗号也切。用于消融。"""
    PUNCT = {".", "!", "?", ";", "...", "\u2026", ","}
    segs, cur = [], []
    for t in doc:
        if t.is_space:
            continue
        if t.text in PUNCT:
            if cur:
                segs.append(cur); cur = []
            continue
        cur.append(t.i)
    if cur:
        segs.append(cur)
    return [sorted(s) for s in segs if s]


def find_conn_loose(doc, i1, i2):
    for ti in range(len(doc)):
        ww = doc[ti].lemma_.lower()
        for name in SK.LOGIC_ALL:
            if ww in STRICT.get(name, set()) | LOOSE_EXTRA.get(name, set()):
                return name, doc[ti].text
    return None, None


def run_set(A, variant):
    orig_split, orig_fn, orig_thr = SK.split_clauses, SK._find_conn, SK.FN_THRESH
    if variant == "comma":
        SK.split_clauses = split_comma
    elif variant == "loose":
        SK._find_conn = find_conn_loose
    elif variant == "nothr":
        SK.FN_THRESH = -1e9
    try:
        hit = seg_ok = usable = err = 0
        detail = []
        for s, gt, cw in A:
            try:
                r = SK.build(s, verbose=False)
            except Exception:
                err += 1
                continue
            if r is None:
                err += 1
                continue
            types = [e["type"] for e in r["edges"]]
            h = gt in types
            seg = len(r["nodes"]) == 2
            hit += h; seg_ok += seg; usable += (h and seg)
            detail.append({"sent": s, "gt": gt, "conn": cw, "types": types,
                           "n_nodes": len(r["nodes"]), "skeleton": r["skeleton"]})
        n = len(A) - err
        return {"n": n, "errors": err,
                "relation_hit": round(hit / max(n, 1), 4),
                "segment_ok": round(seg_ok / max(n, 1), 4),
                "usable": round(usable / max(n, 1), 4),
                "samples": detail[:12]}
    finally:
        SK.split_clauses, SK._find_conn, SK.FN_THRESH = orig_split, orig_fn, orig_thr


def run_B(B, variant):
    orig_thr = SK.FN_THRESH
    if variant == "nothr":
        SK.FN_THRESH = -1e9
    try:
        linked = multi = 0
        for s, _, _ in B:
            try:
                r = SK.build(s, verbose=False)
            except Exception:
                continue
            if r is None:
                continue
            if len(r["nodes"]) >= 2:
                multi += 1
                if r["edges"]:
                    linked += 1
        return {"n": len(B), "multi_clause": multi,
                "linked_without_conn": linked,
                "pollution_rate": round(linked / max(multi, 1), 4)}
    finally:
        SK.FN_THRESH = orig_thr


def main():
    A, B = collect()
    A2 = strict_subset(A)
    print("评测集 A %d 句（有连接词），其中 A2 严格子集 %d 句；B %d 句（无连接词）"
          % (len(A), len(A2), len(B)), flush=True)
    from collections import Counter
    gt_dist = Counter(g for _, g, _ in A)
    gt_dist2 = Counter(g for _, g, _ in A2)
    print("金标准分布 A：", dict(gt_dist), " A2：", dict(gt_dist2), flush=True)

    res = {"A_size": len(A), "A2_size": len(A2), "B_size": len(B),
           "gt_distribution": dict(gt_dist), "gt_distribution_A2": dict(gt_dist2),
           "variants": {}, "variants_A2": {}, "B_set": {}}
    for v in ("full", "loose", "comma", "nothr"):
        print("跑变体 %s …" % v, flush=True)
        res["variants"][v] = run_set(A, v)
        res["variants_A2"][v] = run_set(A2, v)
        res["B_set"][v] = run_B(B, v)
        print("   A : 命中 %.3f 分句 %.3f 可用 %.3f" % (
            res["variants"][v]["relation_hit"], res["variants"][v]["segment_ok"],
            res["variants"][v]["usable"]), flush=True)
        print("   A2: 命中 %.3f 分句 %.3f 可用 %.3f | B 污染率 %.3f" % (
            res["variants_A2"][v]["relation_hit"], res["variants_A2"][v]["segment_ok"],
            res["variants_A2"][v]["usable"], res["B_set"][v]["pollution_rate"]), flush=True)

    json.dump(res, open(os.path.join(OUT, "metrics", "m04_skeleton.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    # 图 8
    names = ["full", "loose", "comma", "nothr"]
    lab = {"full": "当前实现", "loose": "连接词表放宽", "comma": "按逗号切分", "nothr": "去掉 FN 阈值"}
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.0))
    x = np.arange(len(names)); w = 0.26
    for ax, key, title in ((axes[0], "variants", "A：含连接词即算金标准（%d 句）" % len(A)),
                           (axes[1], "variants_A2", "A2：连接词确实引导从句（%d 句）" % len(A2))):
        ax.bar(x - w, [res[key][n]["relation_hit"] for n in names], w, label="关系命中")
        ax.bar(x, [res[key][n]["segment_ok"] for n in names], w, label="分句正确")
        ax.bar(x + w, [res[key][n]["usable"] for n in names], w, label="骨架可用")
        ax.set_xticks(x); ax.set_xticklabels([lab[n] for n in names], rotation=15)
        ax.set_ylabel("比例"); ax.set_title(title); ax.legend(fontsize=8)
    axes[2].bar([lab[n] for n in names],
                [res["B_set"][n]["pollution_rate"] for n in names], color="#C44E52")
    for i, n in enumerate(names):
        axes[2].text(i, res["B_set"][n]["pollution_rate"] + 0.01,
                     "%.3f" % res["B_set"][n]["pollution_rate"], ha="center", fontsize=9)
    axes[2].set_ylabel("污染率"); axes[2].set_title("B：无连接词却被连边")
    axes[2].tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig08_skeleton_eval.png"), dpi=150)
    plt.close(fig)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                      for k, v in res["variants"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
