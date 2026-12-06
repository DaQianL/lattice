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

BASE = ROOT
nlp = spacy.load("en_core_web_md")

# ---------- 加载 75 维关系函数 ----------
z = np.load(os.path.join(BASE,"data","relfn_75_pred.npz"))
U, Vm, bc = z["U"], z["V"], z["b"]
Wp, bp, PC8, Xm, Xs = z["Wp"], z["bp"], z["PC8"], z["Xm"], z["Xs"]
meta = json.load(open(os.path.join(BASE,"data","word_vectors_meta.json"),encoding="utf-8"))
arr = np.load(os.path.join(BASE,"data","word_vectors.npy")).astype(np.float32)
SEM = np.load(os.path.join(BASE,"data","kg_sem_vec.npy")).astype(np.float32)
WORDS = meta["words"]; W = {w:i for i,w in enumerate(WORDS)}
LOGIC = ["因果","目的","承接"]

# 重建 75 维
sem8 = SEM @ PC8
sem8 = sem8/(np.linalg.norm(sem8,axis=1,keepdims=True)+1e-8)
BASE45 = np.concatenate([arr,sem8],axis=1).astype(np.float32)
prof = np.clip(((BASE45-Xm)/Xs)@Wp+bp,0,None).astype(np.float32)
Vec = np.concatenate([BASE45,prof],axis=1).astype(np.float32)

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
    return np.zeros(75,dtype=np.float32), k

def logic_score(vi, vj, k):
    """f_k(i,j) = (U_kᵀ vi)·(Vm_kᵀ vj) + bias"""
    return float((U[k].T@vi)@(Vm[k].T@vj) + bc[k])

# ---------- 句内调制系数 α_k（硬算：按边占比）----------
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
    for k in range(3):
        pu=U[k].T@V.T; pv=Vm[k].T@V.T
        sk=(pu.T@pv + bc[k]).astype(np.float32)
        np.fill_diagonal(sk,0)
        Sraw.append(sk.copy())
        mu=float(sk.mean()); sd=float(sk.std())+1e-8
        sk=(sk-mu)/sd
        S.append(1/(1+np.exp(-np.clip(sk,-30,30))))
    alpha=compute_alpha(Sraw,n)

    # 2) TextRank 中心性
    w=textrank_weights(S,alpha,n,lemmas)

    # 3) 边表
    edges=[]
    # 逻辑边（阈值 + top-k per node）
    for i in range(n):
        cand=[]
        for j in range(n):
            if i==j: continue
            # 功能词不参与逻辑关系（结构先验）
            if lemmas[i] in FUNC_WORDS or lemmas[j] in FUNC_WORDS: continue
            best=max(range(3),key=lambda k:S[k][i,j])
            s=float(S[best][i,j])
            if s>0.68: cand.append((s,best,j))
        cand.sort(reverse=True)
        for s,k,j in cand[:4]:
            edges.append({"h":lemmas[i],"t":lemmas[j],"type":LOGIC[k],
                          "s":round(s,3),"src":"函数","dir":"→"})
    # 句法边（规则层）
    for t in toks:
        if t.head is t or not t.is_alpha: continue
        name=DEP2PHRASE.get(t.dep_)
        if not name: continue
        if t.pos_ in FUNC_POS and t.dep_ in ("det","case","mark"): continue
        hi=next((i for i,x in enumerate(toks) if x.i==t.head.i),None)
        ci=next((i for i,x in enumerate(toks) if x.i==t.i),None)
        if hi is None or ci is None: continue
        # 方向：child → head
        edges.append({"h":lemmas[ci],"t":lemmas[hi],"type":name,
                      "s":1.0,"src":"规则","dir":"→"})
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
        print("   f_k(i,j) = (U_kᵀ v_i)·(Vm_kᵀ v_j) + b_k   (k=因果/目的/承接)")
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

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--demo":
        for s in DEMO: analyze(s,verbose=True)
    elif len(sys.argv)>1:
        analyze(" ".join(sys.argv[1:]),verbose=True)
    else:
        analyze(DEMO[0],verbose=True)
