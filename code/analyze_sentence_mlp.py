# -*- coding: utf-8 -*-
"""
Lattice 句子分析入口
输入一句英文 → 输出：
  ① 每个词的权重（TextRank 式中心性 + 三类侧重 α_k）
  ② 词对关系（句法8类走规则层 / 逻辑3类走函数）
  ③ 方向
并给出这句话的权重函数表达式

用法：
  python analyze_sentence.py "She ate a lot, so she felt sick."
  python analyze_sentence.py --demo          # 20句验收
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
import numpy as np, json, os, sys, math, re
import spacy
from relations import split_clauses

BASE = ROOT
nlp = spacy.load("en_core_web_md")

# ---------- 加载 75 维关系函数 ----------
z = np.load(os.path.join(BASE,"data","relfn_mlp_sentfeat.npz"))
W1,b1,W2,b2,W3,b3 = z["W1"],z["b1"],z["W2"],z["b2"],z["W3"],z["b3"]
Wp, bp, PC8, Xm, Xs = z["Wp"], z["bp"], z["PC8"], z["Xm"], z["Xs"]

# ---------- 语义关系模型（7类，词库级）----------
SEM_RELS = ["上下位","同义","处所","部分-整体","领属","相似","无关系"]
try:
    zs = np.load(os.path.join(BASE,"data","relfn_mlp_semcls.npz"))
    SW1,SB1,SW2,SB2,SW3,SB3 = zs["W1"],zs["b1"],zs["W2"],zs["b2"],zs["W3"],zs["b3"]
    HAS_SEM = True
except Exception:
    HAS_SEM = False
meta = json.load(open(os.path.join(BASE,"data","word_vectors_meta.json"),encoding="utf-8"))
arr = np.load(os.path.join(BASE,"data","word_vectors.npy")).astype(np.float32)
SEM = np.load(os.path.join(BASE,"data","kg_sem_vec.npy")).astype(np.float32)
WORDS = meta["words"]; W = {w:i for i,w in enumerate(WORDS)}
LOGIC = ["因果","目的","承接"]
# 连接词 → 关系类型（逻辑关系的最强信号，扩到 6 类）
CONN = {
 "因果": set("because since therefore thus hence consequently so accordingly for".split()),
 "目的": set("to lest".split()),
 "承接": set("then after before when while once finally later next afterwards".split()),
 "条件": set("if unless whether provided supposing".split()),
 "转折": set("but however yet whereas instead".split()),
 "让步": set("although though despite notwithstanding albeit".split()),
}
COND = set()
LOGIC_ALL = ["因果","目的","承接","条件","转折","让步"]

# ---------- 重建 75 维词向量 ----------
sem8 = SEM @ PC8
sem8 = sem8/(np.linalg.norm(sem8,axis=1,keepdims=True)+1e-8)
BASE45 = np.concatenate([arr,sem8],axis=1).astype(np.float32)
prof = np.clip(((BASE45-Xm)/Xs)@Wp+bp,0,None).astype(np.float32)
SF = np.load(os.path.join(BASE,"data","word_sent_feat.npy")).astype(np.float32)
Vec = np.concatenate([BASE45,prof,SF],axis=1).astype(np.float32)   # 81 维

# 句法标签映射（规则层）
DEP2PHRASE = {
 "nsubj":"主谓","nsubjpass":"主谓","obj":"动宾","dobj":"动宾","iobj":"动宾",
 "amod":"定中","nmod":"定中","nmod:poss":"定中","acl:relcl":"定中","det":"定中",
 "advmod":"状中","advcl":"状中","npadvmod":"状中",
 "acomp":"动补","oprd":"动补","xcomp":"动补",
 "conj":"联合","cc":"联合","aux":"动补","cop":"主谓","mark":"状中","case":"定中",
}
FUNC_POS = {"ADP","CCONJ","SCONJ","DET","PART","PUNCT","AUX","PRON"}
FUNC_WORDS = set("a an the this that these those it its he she they we you i me him her them us my your our their his be is are was were been being have has had do does did of in on at to for from with by and or but if then than as not no so there here what which who whom whose when where why how all some any each every one two more most other another such only very can will would should could may might must shall".split())

def token_vec(t):
    k = t.lemma_.lower()
    if k in W: return Vec[W[k]], k
    return np.zeros(Vec.shape[1], dtype=np.float32), k

def mlp_scores(vi, vj):
    x=np.concatenate([vi,vj]).astype(np.float32)
    z1=np.maximum(x@W1+b1,0); z2=np.maximum(z1@W2+b2,0)
    return z2@W3+b3

def logic_score(vi, vj, k):
    return float(mlp_scores(vi,vj)[k])

def sem_scores(vi, vj):
    """词库级语义关系（上下位/同义/处所…）"""
    if not HAS_SEM: return None
    x=np.concatenate([vi,vj]).astype(np.float32)
    z1=np.maximum(x@SW1+SB1,0); z2=np.maximum(z1@SW2+SB2,0)
    return z2@SW3+SB3

def sem_relation(vi, vj):
    """返回 (关系名, 置信度)"""
    sc=sem_scores(vi,vj)
    if sc is None: return None,0.0
    k=int(sc.argmax()); p=float(np.exp(sc[k])/np.exp(sc).sum())
    return SEM_RELS[k], p

# ---------- 句内调制系数 α_k（硬算：按边占比）----------
def conn_type_of(lemmas):
    """返回句中最强的连接词类型（None 表示无）"""
    cnt={}
    for w in lemmas:
        for name,ws in CONN.items():
            if w in ws: cnt[name]=cnt.get(name,0)+1
    if not cnt: return None
    return max(cnt,key=cnt.get)

def conn_prior(lemmas):
    """返回 3 维 alpha 先验；条件/转折/让步 都归到因果类（对抗性因果）"""
    pri=[0.0,0.0,0.0]
    t=conn_type_of(lemmas)
    if t in LOGIC: pri[LOGIC.index(t)]=1.0
    elif t in ("条件","转折","让步"): pri[0]=1.0
    return pri

def compute_alpha(Sraw, n):
    """Sraw[k] = n×n 原始逻辑分数；α_k = 该类证据强度（超阈值边数×超阈值均值）"""
    vals=[]
    for k in range(3):
        m = Sraw[k] > 1.0        # 原始分>1 才算"有证据"
        cnt = int(m.sum())
        avg = float(Sraw[k][m].mean()) if cnt>0 else 0.0
        vals.append(cnt*avg)
    tot=sum(vals)
    if tot<=0: return [1/3]*3
    # 开方压缩极端值，避免一类独大
    v2=[x**0.5 for x in vals]; t2=sum(v2)
    return [x/t2 for x in v2]

# ---------- TextRank 式中心性（替代简单求和）----------
def textrank_weights(S_norm, alpha, n, lemmas, iters=12, d=0.85):
    """S_norm[k] 已按类标准化到 [0,1]；按 α 加权成一张图，做特征向量中心性"""
    G = np.zeros((n,n),dtype=np.float32)
    for k in range(3):
        G += alpha[k]*S_norm[k]
    np.fill_diagonal(G,0)
    # 功能词不进关系图（但保留少量权重，不归零）
    func_mask=np.array([lemmas[i] in FUNC_WORDS for i in range(n)])
    G[func_mask,:]*=0.2; G[:,func_mask]*=0.2
    # 列归一（转移概率）
    col=G.sum(0); col[col==0]=1
    G=G/col
    w=np.ones(n,dtype=np.float32)/n
    for _ in range(iters):
        nw=(1-d)/n + d*(G@w)
        nw/=nw.sum()+1e-12
        if np.max(np.abs(nw-w))<1e-6: w=nw; break
        w=nw
    return w

# ---------- 主分析 ----------
def analyze(sent, verbose=True):
    doc = nlp(sent)
    toks = [t for t in doc if t.is_alpha and not t.is_space]
    n=len(toks)
    if n==0: return None
    V=np.array([token_vec(t)[0] for t in toks],dtype=np.float32)
    lemmas=[token_vec(t)[1] for t in toks]

    # 1) 三类逻辑分数矩阵（类内标准化，同 v3 权重库）
    S=[]; Sraw=[]
    raw=np.zeros((n,n,4),dtype=np.float32)
    for i in range(n):
        for j in range(n):
            if i!=j: raw[i,j]=mlp_scores(V[i],V[j])
    for k in range(3):
        sk=raw[:,:,k].copy()
        np.fill_diagonal(sk,0)
        Sraw.append(sk.copy())
        mu=float(sk.mean()); sd=float(sk.std())+1e-8
        sk=(sk-mu)/sd
        S.append(1/(1+np.exp(-np.clip(sk,-30,30))))
    alpha=compute_alpha(Sraw,n)
    # 连接词先验融合：有连接词时以它为主
    cp=conn_prior(lemmas)
    if sum(cp)>0:
        cpn=[x/sum(cp) for x in cp]
        alpha=[0.25*a+0.75*c for a,c in zip(alpha,cpn)]

    # 2) TextRank 中心性
    w=textrank_weights(S,alpha,n,lemmas)

    # 3) 边表（三层漏斗）
    edges=[]
    spans = split_clauses(doc)
    # 词 → 分句编号
    span_of={}
    for si,sp in enumerate(spans):
        for ti in sp: span_of[ti]=si
    # 分句中心词（优先实义动词）
    LIGHT_V = {"let","make","have","get","be","do"}
    def _hk(ti):
        t=doc[ti]
        # 优先级：实义动词 > 名词 > 形容词 > 副词 > 助动词（虚化动词降级）
        if t.pos_=="VERB" and t.lemma_.lower() not in LIGHT_V: pr=5
        elif t.pos_ in ("NOUN","PROPN"): pr=4
        elif t.pos_=="ADJ": pr=3
        elif t.pos_=="ADV": pr=2
        elif t.pos_=="VERB": pr=1
        else: pr=0
        return (pr,-ti)
    span_head=[]
    for sp in spans:
        h=max(sp,key=_hk)
        # 段内若有系动词(AUX)且带表语，优先取表语（系表句的中心是形容词/名词）
        for ti in sp:
            if doc[ti].pos_=="AUX" and doc[ti].dep_ in ("ROOT","advcl","conj","relcl","ccomp"):
                for c in doc[ti].children:
                    if c.dep_ in ("acomp","attr","oprd") and c.i in sp:
                        h=c.i; break
                break
        span_head.append(h)

    # --- 第2层：跨分句 + 连接词 → 连接词定类型（最可靠）---
    span_rel={}   # (si,sj) -> 关系名
    for si in range(len(spans)):
        for sj in range(len(spans)):
            if si>=sj: continue
            # 连接词检测：全句范围（句首 because/since 也能抓到）
            rel=None
            for ti in range(len(doc)):
                ww=doc[ti].lemma_.lower()
                for name in LOGIC_ALL:      # 按优先级：因果>目的>承接>条件>转折>让步
                    if ww in CONN[name]: rel=name; break
                if rel: break
            if rel: span_rel[(si,sj)]=rel

    # --- 第1层：同分句 → 句法规则 ---
    for t in toks:
        if t.head is t: continue
        name=DEP2PHRASE.get(t.dep_)
        if not name: continue
        if t.dep_ in ("det","case","mark","aux","cop","cc","advmod") and t.pos_ in FUNC_POS: continue
        if t.lemma_.lower() in FUNC_WORDS and t.pos_ in ("SCONJ","CCONJ","ADP","DET","PART","AUX"): continue
        # 连接词一律不参与句法关系
        _is_conn=any(t.lemma_.lower() in ws for ws in CONN.values())
        if _is_conn: continue
        hi=next((i for i,x in enumerate(toks) if x.i==t.head.i),None)
        ci=next((i for i,x in enumerate(toks) if x.i==t.i),None)
        if hi is None or ci is None: continue
        if span_of.get(t.i)!=span_of.get(t.head.i): continue   # 跨分句不走句法
        edges.append({"h":lemmas[ci],"t":lemmas[hi],"type":name,
                      "s":1.0,"src":"规则","dir":"→"})

    # --- 第2层落地：连接词关系（分句中心词之间）---
    for (si,sj),rel in span_rel.items():
        hi=span_head[si]; hj=span_head[sj]
        ai=next((i for i,x in enumerate(toks) if x.i==hi),None)
        aj=next((i for i,x in enumerate(toks) if x.i==hj),None)
        if ai is None or aj is None: continue
        # 连接词类型直接用；分数取对应逻辑类的分（条件/转折/让步映射到因果类）
        if rel in LOGIC:
            sc=float(Sraw[LOGIC.index(rel)][ai,aj])
        else:
            sc=float(Sraw[0][ai,aj])   # 条件/转折/让步 借用因果类的分
        edges.append({"h":lemmas[ai],"t":lemmas[aj],"type":rel,
                      "s":round(sc,3),"src":"连接词","dir":"→"})

    # --- 第3层：跨分句无连接词 → 函数判 ---
    for si in range(len(spans)):
        for sj in range(si+1,len(spans)):
            if (si,sj) in span_rel: continue
            hi=span_head[si]; hj=span_head[sj]
            ai=next((i for i,x in enumerate(toks) if x.i==hi),None)
            aj=next((i for i,x in enumerate(toks) if x.i==hj),None)
            if ai is None or aj is None: continue
            # 双向比较，取更高的方向
            k1=max(range(3),key=lambda k:Sraw[k][ai,aj]); s1=float(Sraw[k1][ai,aj])
            k2=max(range(3),key=lambda k:Sraw[k][aj,ai]); s2=float(Sraw[k2][aj,ai])
            if s1>=s2: best,sc,h_i,t_i=k1,s1,ai,aj
            else: best,sc,h_i,t_i=k2,s2,aj,ai
            if sc>0.5:
                edges.append({"h":lemmas[h_i],"t":lemmas[t_i],"type":LOGIC[best],
                              "s":round(sc,3),"src":"函数","dir":"→"})

    # --- 补充：实词之间的强逻辑边（无连接词时的候选）---
    if not span_rel:
        for i in range(n):
            if lemmas[i] in FUNC_WORDS: continue
            for j in range(n):
                if i==j or lemmas[j] in FUNC_WORDS: continue
                if span_of.get(toks[i].i)==span_of.get(toks[j].i): continue
                best=max(range(3),key=lambda k:S[k][i,j])
                sc=float(S[best][i,j])
                if sc>0.66:
                    edges.append({"h":lemmas[i],"t":lemmas[j],"type":LOGIC[best],
                                  "s":round(sc,3),"src":"函数","dir":"→"})
    seen=set(); uniq=[]
    for e in sorted(edges,key=lambda x:-x["s"]):
        key=(e["h"],e["t"],e["type"])
        if key in seen: continue
        seen.add(key); uniq.append(e)
    edges=uniq
    edges.sort(key=lambda e:-e["s"])

    if verbose:
        print("="*76)
        print("句：",sent)
        print("整句调制 α：", "  ".join("%s %.3f"%(LOGIC[k],alpha[k]) for k in range(3)))
        print("-"*76)
        print("【词权重 TextRank 中心性】")
        for i in np.argsort(-w):
            print("   %-14s %.4f  (%s)"%(toks[i].text,w[i],lemmas[i]))
        print("-"*76)
        print("【关系边】")
        for e in edges[:14]:
            print("   %-12s %s %-12s %-6s %.3f  [%s]"%(
                e["h"],e["dir"],e["t"],e["type"],e["s"],e["src"]))
        # 函数表达式
        print("-"*76)
        print("【这句话的权重函数表达式】")
        terms=[]
        for k in range(3):
            terms.append("α_%s·S_%s(k)"%(LOGIC[k],LOGIC[k]))
        print("   w = TextRank( %s )" % " + ".join(terms))
        print("   其中 α = [%s]" % ", ".join("%.3f"%a for a in alpha))
        print("   f_k(i,j) = MLP([v_i ; v_j])[k]   (162→128→64→4, 含句子级特征)")
        print("   w_i = (1-d)/N + d·Σ_j (w_j · G[j,i] / Σ_l G[j,l]))   d=0.85")
    return {"sent":sent,"alpha":alpha,"weights":w,"lemmas":lemmas,
            "tokens":[t.text for t in toks],"edges":edges}

# ---------- demo ----------
DEMO=[
 "She ate a lot, so she felt sick.",
 "He was tired because the work was hard.",
 "The rain cancelled the game because the field was flooded.",
 "It rained. We stayed home.",
 "The government announced a new tax policy yesterday.",
 "Although it was raining, we went out.",
 "If you study hard, you will pass the exam.",
 "I bought a book and she read it.",
 "The man who came here is my brother.",
 "Because the road was closed, the bus was delayed.",
 "He did not go because he was ill.",
 "The company fired him, so he sued them.",
 "When the sun sets, the sky turns red.",
 "We need food and water to survive.",
 "She smiled, then left the room.",
 "The dog barked at the stranger.",
 "Since you are here, let us begin.",
 "He worked hard but failed.",
 "The news surprised everyone.",
 "After the rain stopped, we went for a walk.",
]

def sem_query(w1, w2, topk=3):
    """词库级语义关系查询（独立于句子分析）"""
    if not HAS_SEM: print("语义模型未加载"); return
    i1, i2 = W.get(w1), W.get(w2)
    if i1 is None or i2 is None:
        print("词不在表内"); return
    sc = sem_scores(Vec[i1], Vec[i2])
    p = np.exp(sc - sc.max()); p = p/p.sum()
    order = np.argsort(-p)[:topk]
    print("%s ↔ %s" % (w1, w2))
    for k in order:
        print("   %-8s %.3f" % (SEM_RELS[k], p[k]))

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--demo":
        for s in DEMO: analyze(s,verbose=True)
    elif len(sys.argv)>2 and sys.argv[1]=="--sem":
        sem_query(sys.argv[2], sys.argv[3])
    elif len(sys.argv)>1:
        analyze(" ".join(sys.argv[1:]),verbose=True)
    else:
        analyze(DEMO[0],verbose=True)
