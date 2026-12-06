# -*- coding: utf-8 -*-
"""24 个关系函数：8 个短语关系（词×词）+ 16 个逻辑关系（分句×分句）。
统一骨架  f_k = sigmoid(a·ρ + b·δ + c·π + d·ε + e)
其中 ρ=角色相容  δ=距离衰减  π=词类相容  ε=依存先验（逻辑类换成连词/共享词）
"""
import json, math, os

# ---------- 24 种关系定义 ----------
# (名称, 类型, 参数 a角色 b距离 c词类 d依存/连词 e偏置)
PHRASE_RULES = [
    ("主谓",   1.2, 0.5, 0.8, 2.6, -3.2),
    ("动宾",   1.3, 0.5, 0.8, 2.6, -3.2),
    ("定中",   0.8, 0.8, 1.6, 2.4, -3.4),
    ("状中",   0.8, 0.8, 1.2, 2.4, -3.4),
    ("动补",   0.6, 1.5, 0.6, 2.2, -3.0),
    ("联合",   0.5, 0.6, 1.0, 2.0, -2.8),
    ("同位",   0.9, 1.8, 1.2, 2.0, -3.6),
    ("连动",   1.0, 1.2, 0.5, 2.2, -3.2),
]

LOGIC_RULES = [
    ("并列",   0.5, 0.5, 0.6, 2.5, -3.2),
    ("递进",   0.4, 0.5, 0.6, 2.5, -3.4),
    ("承接",   0.5, 0.8, 0.5, 2.3, -3.0),
    ("选择",   0.4, 0.5, 0.6, 2.5, -3.4),
    ("解说",   0.4, 0.5, 0.8, 2.4, -3.4),
    ("举例",   0.4, 0.5, 0.8, 2.4, -3.4),
    ("重述",   0.4, 0.5, 0.8, 2.4, -3.6),
    ("转折",   0.6, 0.5, 0.6, 2.6, -3.2),
    ("让步",   0.6, 0.5, 0.6, 2.6, -3.2),
    ("因果",   0.7, 0.5, 0.6, 2.8, -3.0),
    ("条件",   0.6, 0.5, 0.6, 2.6, -3.2),
    ("反条件", 0.5, 0.5, 0.6, 2.6, -3.4),
    ("假设",   0.6, 0.5, 0.6, 2.6, -3.2),
    ("目的",   0.6, 0.5, 0.6, 2.6, -3.2),
    ("比较",   0.6, 0.6, 0.8, 2.4, -3.3),
    ("例外",   0.4, 0.5, 0.8, 2.4, -3.6),
]

PHRASE_NAMES = [r[0] for r in PHRASE_RULES]
LOGIC_NAMES = [r[0] for r in LOGIC_RULES]
ALL_NAMES = PHRASE_NAMES + LOGIC_NAMES

# ---------- 连接词表（英文 + 中文）----------
CONNECTIVES = {
    "并列":   {"and", "also", "besides", "moreover", "furthermore", "likewise",
               "和", "与", "也", "又", "同时", "并"},
    "递进":   {"even", "not only", "what is more", "而且", "并且", "不但", "不仅",
               "甚至", "况且", "何况"},
    "承接":   {"then", "after", "before", "when", "once", "finally", "next",
               "然后", "接着", "于是", "后来", "便"},
    "选择":   {"or", "either", "neither", "alternatively", "rather",
               "或者", "还是", "要么"},
    "解说":   {"i.e.", "namely", "that is", "in other words",
               "即", "也就是说", "换句话说"},
    "举例":   {"e.g.", "for example", "for instance", "such as",
               "例如", "比如", "譬如"},
    "重述":   {"overall", "in short", "in sum", "to sum up",
               "总之", "综上", "总而言之"},
    "转折":   {"but", "however", "yet", "instead", "nevertheless", "nonetheless",
               "whereas", "still",
               "但是", "可是", "然而", "不过", "却", "反而", "只是"},
    "让步":   {"although", "though", "even if", "even though", "despite",
               "in spite of", "while", "albeit",
               "虽然", "尽管", "即使", "哪怕", "就算", "纵然"},
    "因果":   {"because", "since", "so", "therefore", "thus", "hence",
               "consequently", "as a result", "for",
               "因为", "由于", "所以", "因此", "因而", "既然", "故"},
    "条件":   {"if", "unless", "provided", "as long as", "whether", "in case",
               "只要", "只有", "无论", "不管", "除非", "凡是"},
    "反条件": {"otherwise", "or else", "else",
               "否则", "不然", "要不然"},
    "假设":   {"suppose", "supposing", "imagine", "assume", "assuming",
               "如果", "假如", "要是", "万一", "倘若", "假使"},
    "目的":   {"so that", "in order to", "in order that", "lest", "for the purpose",
               "为了", "以便", "以免", "免得", "好让"},
    "比较":   {"than", "as", "like", "similarly", "compared", "whereas",
               "比起", "像", "如同", "与其", "不如", "宁可"},
    "例外":   {"except", "except for", "apart from", "other than", "but for",
               "除了", "除去", "除开"},
}

# 因果/条件类的方向标记：这些词出现在“原因/条件”那一侧
CAUSE_SIDE = {"because", "since", "as", "for", "if", "unless", "although", "though",
              "while", "despite", "when", "before", "after",
              "因为", "由于", "既然", "如果", "假如", "要是", "万一", "虽然",
              "尽管", "即使", "只要", "只有", "为了"}

# 依存标签 -> 短语关系（第 1 级规则直判）
DEP2PHRASE = {
    "nsubj": "主谓", "nsubj:pass": "主谓", "csubj": "主谓", "csubj:pass": "主谓",
    "expl": "主谓",
    "obj": "动宾", "iobj": "动宾", "dative": "动宾",
    "det": "定中", "amod": "定中", "nummod": "定中", "nmod:poss": "定中",
    "acl": "定中", "acl:relcl": "定中", "appos": "同位",
    "advmod": "状中", "obl": "状中", "npadvmod": "状中", "advcl": "状中",
    "xcomp": "动补", "acomp": "动补", "attr": "动补", "oprd": "动补",
    "compound": "动补", "compound:prt": "动补",
    "conj": "联合", "cc": "联合", "flat": "联合",
}


def sigmoid(x):
    if x < -30: return 0.0
    if x > 30: return 1.0
    return 1.0 / (1.0 + math.exp(-x))


class RelationScorer:
    """持有两张先验表 R(18×18 角色相容) 与 P(8×8 词类相容)"""

    def __init__(self, prior_path=None):
        self.R = [[0.5] * 18 for _ in range(18)]
        self.P = [[0.5] * 8 for _ in range(8)]
        self.meta = {}
        if prior_path and os.path.exists(prior_path):
            d = json.load(open(prior_path, encoding="utf-8"))
            self.R = d["R"]
            self.P = d["P"]
            self.meta = {"roles": d["dims"][:18], "pos": d["dims"][18:26]}

    # ---- 特征 ----
    @staticmethod
    def _argmax(v):
        return max(range(len(v)), key=lambda i: v[i])

    def rho(self, vi, vj):
        return self.R[self._argmax(vi[:18])][self._argmax(vj[:18])]

    def pi(self, vi, vj):
        return self.P[self._argmax(vi[18:26])][self._argmax(vj[18:26])]

    @staticmethod
    def delta(i, j, tau=2.5):
        return math.exp(-abs(i - j) / tau)

    # ---- 打分 ----
    def score_phrase(self, vi, vj, i, j, has_dep):
        rho, pi, dl = self.rho(vi, vj), self.pi(vi, vj), self.delta(i, j)
        eps = 1.0 if has_dep else 0.0
        out = {}
        for name, a, b, c, d, e in PHRASE_RULES:
            out[name] = sigmoid(a * rho + b * dl + c * pi + d * eps + e)
        return out

    def score_logic(self, sp, sq, dist, conn_hit, shared):
        """sp/sq: 分句向量; conn_hit: {类名: 0/1}; shared: 共享实词比例"""
        rho = self.rho(sp, sq)
        pi = self.pi(sp, sq)
        dl = math.exp(-dist / 3.0)
        out = {}
        for name, a, b, c, d, e in LOGIC_RULES:
            k = conn_hit.get(name, 0.0)
            out[name] = sigmoid(a * rho + b * dl + c * pi + d * k + 0.6 * shared + e)
        return out


# ---------- 分句切分 ----------
# 切这四类从句 + 前置 ccomp（"..., so he sued them" 里的前半句会被标成 ccomp）
# 不切：后置 ccomp（宾语从句）、xcomp（补语）、csubj（主语从句）
CLAUSE_DEPS = ("advcl", "conj", "acl:relcl", "parataxis", "ccomp")


def split_clauses(doc):
    """分句：句末标点 + 有谓语的从句；逗号不切（列举/状语/同位语不是逻辑单元）"""
    CONTENT = ("VERB","NOUN","PROPN","ADJ","ADV","NUM")
    CONJ_POS = ("CCONJ","SCONJ")
    PUNCT = {".","!","?",";","...","\u2026"}

    # 1) 只按句末标点切成粗段。逗号不切——否则 "clothes, shoes, bags" 会被拆成三段
    segs, cur = [], []
    for t in doc:
        if t.is_space: continue
        if t.text in PUNCT:
            if cur: segs.append(cur); cur=[]
            continue
        cur.append(t.i)
    if cur: segs.append(cur)
    if not segs: segs=[[t.i for t in doc if t.is_alpha]]

    # 2) 每段内按从句依赖细分
    spans=[]
    for seg in segs:
        segset=set(seg); used=set(); subs=[]
        for t in doc:
            if t.i not in segset: continue
            # 使役动词(let/make/have/help)的补足语不单独成段
            if t.dep_ in ("ccomp","xcomp") and t.head.lemma_.lower() in ("let","make","have","help","get"):
                continue
            # 后置 ccomp 是宾语从句（"It is hoped that..."），属于主句，不切
            if t.dep_ == "ccomp" and t.i > t.head.i:
                continue
            if t.dep_ in CLAUSE_DEPS and t.head is not t and t.pos_ in ("VERB","AUX","ADJ"):
                idxs=[x.i for x in t.subtree if x.i in segset and not x.is_punct]
                if not idxs or set(idxs)&used: continue
                subs.append(idxs); used|=set(idxs)
        rest=[i for i in seg if i not in used and not doc[i].is_punct]
        if rest: subs.append(rest)
        subs.sort(key=lambda x:min(x))
        spans.extend(subs)

    # 3) 合并：没有谓语的段并回相邻段（列举项/状语/同位语不该独立成句）
    def has_pred(sp): return any(doc[i].pos_ in ("VERB","AUX") for i in sp)
    merged=[]
    for sp in spans:
        sp=list(sp)
        if not sp: continue
        if merged and not has_pred(sp):
            merged[-1]=merged[-1]+sp
        elif merged and not has_pred(merged[-1]):
            merged[-1]=merged[-1]+sp
        else:
            merged.append(sp)

    # 4) 段尾连词归到下一段
    for i in range(len(merged)-1):
        while len(merged[i])>1 and doc[merged[i][-1]].pos_ in CONJ_POS:
            merged[i+1]=[merged[i].pop()]+merged[i+1]

    return [sorted(m) for m in merged if m]


def connective_of(doc, span, conn_map=None):
    """返回该分句里命中的连接词及其所属关系类"""
    conn_map = conn_map or CONNECTIVES
    hits = []
    for i in span:
        w = doc[i].lower_
        for name, words in conn_map.items():
            if w in words:
                hits.append((name, w))
    return hits


def jaccard_content(doc, s1, s2):
    a = {doc[i].lemma_.lower() for i in s1 if doc[i].pos_ in ("NOUN", "VERB", "ADJ", "PROPN")}
    b = {doc[i].lemma_.lower() for i in s2 if doc[i].pos_ in ("NOUN", "VERB", "ADJ", "PROPN")}
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def span_vec(M, idxs, weights=None):
    if weights is None:
        return M[idxs].mean(axis=0)
    w = weights[idxs]
    return (M[idxs] * w[:, None]).sum(axis=0) / max(w.sum(), 1e-9)
