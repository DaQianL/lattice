# -*- coding: utf-8 -*-
"""51维关系函数：37维(角色/词类/形态) + 6维关系画像 + 8维语义主成分
对照跑：严格版(画像只用训练边) vs 全量版(画像用全部KG边，有泄漏风险)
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
import numpy as np, json, random, time, os, sys

np.random.seed(42); random.seed(42)
BASE = ROOT
arr = np.load(os.path.join(BASE,"data","word_vectors.npy")).astype(np.float32)  # (V,37)
SEM = np.load(os.path.join(BASE,"data","kg_sem_vec.npy")).astype(np.float32)   # (V,300)
meta = json.load(open(os.path.join(BASE,"data","word_vectors_meta.json"),encoding="utf-8"))
WORDS = meta["words"]; W = {w:i for i,w in enumerate(WORDS)}
DIMS = meta["dims"]
pairs = json.load(open(os.path.join(BASE,"data","kg_pairs.json"),encoding="utf-8"))
RELS = ["因果","目的","承接","无关系"]; K=4; R=8
FUNC = set("the a an be is are was were been being have has had do does did of in on at to for from with by and or but if then than that this these those it its he she they we you i me him her them us my your our their his as not no so there here what which who whom whose when where why how all some any each every one two more most other another such only very can will would should could may might must shall".split())

# ---------- 留出整词 ----------
allwords = sorted({w for v in pairs.values() for p in v for w in p})
holdout = set(random.sample(allwords, int(len(allwords)*0.2)))
pos_by_rel = {}
for rel in RELS[:-1]:
    pos_by_rel[rel] = [(p[0],p[1]) for p in pairs[rel] if p[0] in W and p[1] in W]
train_pos,test_pos = {},{}
for rel,v in pos_by_rel.items():
    random.shuffle(v)
    train_pos[rel] = [p for p in v if p[0] not in holdout and p[1] not in holdout]
    test_pos[rel]  = [p for p in v if p[0] in holdout or p[1] in holdout]
print("训练正:", {r:len(v) for r,v in train_pos.items()})

# ---------- 语义主成分 8 维（无监督，全词表 fit，不算泄漏）----------
# 只在非 holdout 词上 fit PCA，避免测试词语义参与拟合
fit_idx = [W[w] for w in allwords if w not in holdout and np.linalg.norm(SEM[W[w]])>0]
Xs = SEM[fit_idx]
Xs = Xs - Xs.mean(0)
U,S,Vt = np.linalg.svd(Xs, full_matrices=False)
PC8 = Vt[:8].T.astype(np.float32)   # (300,8)
print("语义主成分解释方差(前8):", np.round((S[:8]**2)/(S**2).sum(),3))

# ---------- 6 维关系画像 ----------
def build_profile(train_only=True):
    """输出 (V,6): 因果out/in, 目的out/in, 承接out/in
       train_only=True 时 holdout 词画像为 0（严格无泄漏）"""
    prof = np.zeros((len(WORDS),6), dtype=np.float32)
    src = {}
    for k,rel in enumerate(RELS[:-1]):
        src[rel] = train_pos[rel] if train_only else pos_by_rel[rel]
    for k,rel in enumerate(RELS[:-1]):
        for a,b in src[rel]:
            if train_only and (a in holdout or b in holdout): continue
            prof[W[a], k*2] += 1
            prof[W[b], k*2+1] += 1
    # log1p + 按列最大归一
    prof = np.log1p(prof)
    mx = prof.max(0); mx[mx==0]=1
    return prof / mx

def build_vec51(prof):
    sem8 = SEM @ PC8                      # (V,8)
    sem8 = sem8 / (np.linalg.norm(sem8,axis=1,keepdims=True)+1e-8)
    return np.concatenate([arr, prof, sem8], axis=1).astype(np.float32)

# ---------- 数据集 ----------
pos_set = set(p for v in pos_by_rel.values() for p in v)
nonhold = [w for w in allwords if w not in holdout]
def gen_neg(pool,n,exclude):
    out,seen=[],set()
    while len(out)<n:
        a=random.choice(pool); b=random.choice(pool)
        if a==b or (a,b) in exclude or (b,a) in exclude or (a,b) in seen: continue
        seen.add((a,b)); out.append((a,b))
    return out
neg_train = gen_neg(nonhold, sum(len(v) for v in train_pos.values()), pos_set)
neg_test  = gen_neg(allwords, sum(len(v) for v in test_pos.values()), pos_set)

train=[]
for rel in RELS[:-1]:
    for a,b in train_pos[rel]: train.append((a,b,RELS.index(rel)))
for a,b in neg_train: train.append((a,b,3))
random.shuffle(train)
test=[]
for rel in RELS[:-1]:
    for a,b in test_pos[rel]: test.append((a,b,RELS.index(rel)))
for a,b in neg_test: test.append((a,b,3))
print("样本: 训练%d 留出%d" % (len(train),len(test)))

# ---------- 拟合 ----------
def idf_w(a,b):
    fa=min(json_freq.get(a,1),100000); fb=min(json_freq.get(b,1),100000)
    w=(1/np.sqrt(fa)*1000 * 1/np.sqrt(fb)*1000)**0.5
    pen=0.3 if (a in FUNC or b in FUNC) else 1.0
    return float(np.clip(w*pen,0.2,3.0))
json_freq = dict(zip(WORDS, meta["freqs"]))

def fit(Vec, epochs=80, lr=0.2, l1=0.0001, dilut=True):
    d=Vec.shape[1]
    U=np.random.randn(K,d,R).astype(np.float32)*0.5
    Vm=np.random.randn(K,d,R).astype(np.float32)*0.5
    bc=np.zeros(K,dtype=np.float32)
    ia=np.array([W[a] for a,b,y in train]); ib=np.array([W[b] for a,b,y in train])
    yy=np.array([y for a,b,y in train])
    cnt=np.array([len(train_pos[RELS[y]]) if y<3 else len(neg_train) for a,b,y in train],dtype=float)
    cw=(cnt.max()/cnt)**0.5 if dilut else np.ones(len(train))
    sw=np.array([idf_w(a,b) for a,b,y in train],dtype=np.float32)*cw.astype(np.float32)
    sw=np.clip(sw,0.05,5.0)
    X,Y=Vec[ia],Vec[ib]; n=len(train)
    for ep in range(epochs):
        cur_lr=lr*(0.9**(ep//10))
        idx=np.random.permutation(n); loss=0
        for s in range(0,n,2048):
            j=idx[s:s+2048]; x,z=X[j],Y[j]
            sc=np.zeros((len(j),K),dtype=np.float32); xs={};zs={}
            for k in range(K):
                xk=x@U[k]; zk=z@Vm[k]; xs[k]=xk; zs[k]=zk
                sc[:,k]=(xk*zk).sum(1)+bc[k]
            sc-=sc.max(1,keepdims=True); ex=np.exp(sc); p=ex/ex.sum(1,keepdims=True)
            tgt=np.eye(K,dtype=np.float32)[yy[j]]
            loss+=-(tgt*np.log(p+1e-8)).sum()
            for k in range(K):
                delta=(p[:,k]-tgt[:,k])*sw[j]
                gU=x.T@(delta[:,None]*zs[k])/len(j)
                gV=z.T@(delta[:,None]*xs[k])/len(j)
                U[k]-=cur_lr*(gU+l1*np.sign(U[k]))
                Vm[k]-=cur_lr*(gV+l1*np.sign(Vm[k]))
                bc[k]-=cur_lr*delta.mean()
        if (ep+1)%20==0: print("    ep%2d loss %.0f"%(ep+1,loss),flush=True)
    ia2=np.array([W[a] for a,b,y in test]); ib2=np.array([W[b] for a,b,y in test])
    yy2=np.array([y for a,b,y in test]); x2,z2=Vec[ia2],Vec[ib2]
    sc2=np.zeros((len(yy2),K),dtype=np.float32)
    for k in range(K): sc2[:,k]=((x2@U[k])*(z2@Vm[k])).sum(1)+bc[k]
    pred=sc2.argmax(1); acc=(pred==yy2).mean()
    per={}
    for k,r in enumerate(RELS):
        m=yy2==k
        if m.sum(): per[r]=round(float((pred[m]==k).mean()),3)
    A=np.einsum("kir,kjr->kij",U,Vm)
    detail={}
    names=DIMS+["因果发起","因果承受","目的发起","目的承受","承接发起","承接承受"]+["sem%d"%i for i in range(8)]
    for k,r in enumerate(RELS[:-1]):
        ak=A[k]; flat=np.argsort(-np.abs(ak).ravel())[:4]
        tops=[]
        for f in flat:
            i,j=divmod(int(f),d)
            tops.append("%s×%s=%.2f"%(names[i],names[j],ak[i,j]))
        detail[r]=tops
    return acc,per,detail,(U,Vm,bc)

if __name__=="__main__":
    t0=time.time(); results={}
    for strict in (True,False):
        tag="严格(画像仅训练边)" if strict else "全量(画像含测试边)"
        print("\n=== %s ==="%tag,flush=True)
        prof=build_profile(train_only=strict)
        Vec=build_vec51(prof)
        acc,per,detail,params=fit(Vec)
        print("  留出准确率 %.4f | %s"%(acc,per),flush=True)
        for r,t in detail.items(): print("    %s: %s"%(r,"  ".join(t)),flush=True)
        results[tag]={"acc":acc,"per":per}
        if strict:
            np.savez(os.path.join(BASE,"data","relfn_51_strict.npz"),
                     U=params[0],V=params[1],b=params[2],PC8=PC8,acc=acc)
    print("\n=== 对照 ===",flush=True)
    for k,v in results.items(): print("  %-24s %.4f %s"%(k,v["acc"],v["per"]),flush=True)
    print("耗时 %.0fs"%(time.time()-t0),flush=True)
