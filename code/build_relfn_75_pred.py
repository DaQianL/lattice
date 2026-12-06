# -*- coding: utf-8 -*-
"""51维 v2：关系画像改为"预测"而非"统计表"
步骤：
1. 用训练边统计有画像的词（非holdout）→ 标签 Y_profile (6维)
2. 训 45→6 预测器（37角色 + 8语义主成分 → 6维画像）
3. 给全词表预测画像（含holdout新词）
4. 关系函数训练/测试统一用预测画像，重跑双线性
防泄漏：预测器只吃词的 37维+语义（与关系标签无关），不碰测试边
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
import numpy as np, json, random, time, os

np.random.seed(42); random.seed(42)
BASE = ROOT
arr = np.load(os.path.join(BASE,"data","word_vectors.npy")).astype(np.float32)
SEM = np.load(os.path.join(BASE,"data","kg_sem_vec.npy")).astype(np.float32)
meta = json.load(open(os.path.join(BASE,"data","word_vectors_meta.json"),encoding="utf-8"))
WORDS=meta["words"]; W={w:i for i,w in enumerate(WORDS)}; DIMS=meta["dims"]
pairs=json.load(open(os.path.join(BASE,"data","kg_pairs.json"),encoding="utf-8"))
RELS=["因果","目的","承接","无关系"]; K=4; R=8
FUNC=set("the a an be is are was were been being have has had do does did of in on at to for from with by and or but if then than that this these those it its he she they we you i me him her them us my your our their his as not no so there here what which who whom whose when where why how all some any each every one two more most other another such only very can will would should could may might must shall".split())

# ---------- 留出 ----------
allwords=sorted({w for v in pairs.values() for p in v for w in p})
holdout=set(random.sample(allwords,int(len(allwords)*0.2)))
pos_by_rel={r:[(p[0],p[1]) for p in pairs[r] if p[0] in W and p[1] in W] for r in RELS[:-1]}
train_pos={}; test_pos={}
for r,v in pos_by_rel.items():
    random.shuffle(v)
    train_pos[r]=[p for p in v if p[0] not in holdout and p[1] not in holdout]
    test_pos[r]=[p for p in v if p[0] in holdout or p[1] in holdout]

# ---------- 语义8主成分 ----------
fit_idx=[W[w] for w in allwords if w not in holdout and np.linalg.norm(SEM[W[w]])>0]
Xs=SEM[fit_idx]-SEM[fit_idx].mean(0)
U,S,Vt=np.linalg.svd(Xs,full_matrices=False)
PC8=Vt[:32].T.astype(np.float32)
sem8=SEM@PC8; sem8=sem8/(np.linalg.norm(sem8,axis=1,keepdims=True)+1e-8)
BASE45=np.concatenate([arr,sem8],axis=1).astype(np.float32)  # (V,45)

# ---------- 真实画像（仅训练边）----------
true_prof=np.zeros((len(WORDS),6),dtype=np.float32)
for k,r in enumerate(RELS[:-1]):
    for a,b in train_pos[r]:
        true_prof[W[a],k*2]+=1; true_prof[W[b],k*2+1]+=1
true_prof=np.log1p(true_prof); mx=true_prof.max(0); mx[mx==0]=1; true_prof/=mx
has_prof=true_prof.sum(1)>0
print("有真实画像的词:",int(has_prof.sum()),"| holdout中有画像:",sum(1 for w in holdout if has_prof[W[w]]))

# ---------- 训画像预测器 69→6（Ridge闭式解）----------
Xtr=BASE45[has_prof]; Ytr=true_prof[has_prof]
Xm=Xtr.mean(0); Xs2=Xtr.std(0); Xs2[Xs2<1e-6]=1
Xn=(Xtr-Xm)/Xs2
lam=5.0
Wp=np.linalg.solve(Xn.T@Xn+lam*np.eye(BASE45.shape[1]), Xn.T@Ytr).astype(np.float32)
bp=Ytr.mean(0).astype(np.float32)
pred_prof=np.clip(((BASE45-Xm)/Xs2)@Wp+bp,0,None).astype(np.float32)
# 评估预测器本身（留出词上：它们没有真实画像可对比，只能看输出分布）
print("预测画像均值:",np.round(pred_prof.mean(0),3))
print("holdout词预测画像均值:",np.round(pred_prof[[W[w] for w in holdout]].mean(0),3))

Vec=np.concatenate([BASE45,pred_prof],axis=1).astype(np.float32)  # (V,51)
print("75维矩阵:",Vec.shape)

# ---------- 数据集 ----------
pos_set=set(p for v in pos_by_rel.values() for p in v)
nonhold=[w for w in allwords if w not in holdout]
def gen_neg(pool,n,exclude):
    out,seen=[],set()
    while len(out)<n:
        a=random.choice(pool); b=random.choice(pool)
        if a==b or (a,b) in exclude or (b,a) in exclude or (a,b) in seen: continue
        seen.add((a,b)); out.append((a,b))
    return out
neg_train=gen_neg(nonhold,sum(len(v) for v in train_pos.values()),pos_set)
neg_test=gen_neg(allwords,sum(len(v) for v in test_pos.values()),pos_set)
train=[]
for r in RELS[:-1]:
    for a,b in train_pos[r]: train.append((a,b,RELS.index(r)))
for a,b in neg_train: train.append((a,b,3))
random.shuffle(train)
test=[]
for r in RELS[:-1]:
    for a,b in test_pos[r]: test.append((a,b,RELS.index(r)))
for a,b in neg_test: test.append((a,b,3))
print("样本: 训练%d 留出%d"%(len(train),len(test)))

json_freq=dict(zip(WORDS,meta["freqs"]))
def idf_w(a,b):
    fa=min(json_freq.get(a,1),100000); fb=min(json_freq.get(b,1),100000)
    w=(1/np.sqrt(fa)*1000*1/np.sqrt(fb)*1000)**0.5
    return float(np.clip(w*(0.3 if a in FUNC or b in FUNC else 1),0.2,3.0))

def fit(epochs=80,lr=0.2,l1=0.0001,dilut=True):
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
        cur=lr*(0.9**(ep//10)); idx=np.random.permutation(n); loss=0
        for s in range(0,n,2048):
            j=idx[s:s+2048]; x,z=X[j],Y[j]
            sc=np.zeros((len(j),K),dtype=np.float32); xs={};zs={}
            for k in range(K):
                xk=x@U[k]; zk=z@Vm[k]; xs[k]=xk; zs[k]=zk
                sc[:,k]=(xk*zk).sum(1)+bc[k]
            sc-=sc.max(1,keepdims=True); ex=np.exp(sc); p=ex/ex.sum(1,keepdims=True)
            tgt=np.eye(K,dtype=np.float32)[yy[j]]; loss+=-(tgt*np.log(p+1e-8)).sum()
            for k in range(K):
                delta=(p[:,k]-tgt[:,k])*sw[j]
                U[k]-=cur*(x.T@(delta[:,None]*zs[k])/len(j)+l1*np.sign(U[k]))
                Vm[k]-=cur*(z.T@(delta[:,None]*xs[k])/len(j)+l1*np.sign(Vm[k]))
                bc[k]-=cur*delta.mean()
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
    names=DIMS+["sem%d"%i for i in range(32)]+["因果发起","因果承受","目的发起","目的承受","承接发起","承接承受"]
    detail={}
    for k,r in enumerate(RELS[:-1]):
        flat=np.argsort(-np.abs(A[k]).ravel())[:4]
        detail[r]=["%s×%s=%.2f"%(names[i],names[j],A[k][i,j]) for i,j in [divmod(int(f),d) for f in flat]]
    return acc,per,detail,(U,Vm,bc)

if __name__=="__main__":
    t0=time.time()
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="smoke":
        mtrain=train[:10000]; globals()["train"]=mtrain
        acc,per,detail,_=fit(epochs=10)
        print("75维冒烟 acc %.4f %s"%(acc,per))
    else:
        acc,per,detail,params=fit()
        print("\n留出准确率 %.4f | %s"%(acc,per))
        for r,t in detail.items(): print("  %s: %s"%(r,"  ".join(t)))
        np.savez(os.path.join(BASE,"data","relfn_75_pred.npz"),
                 U=params[0],V=params[1],b=params[2],Wp=Wp,bp=bp,PC8=PC8,
                 Xm=Xm,Xs=Xs2,acc=acc)
        print("已保存 relfn_75_pred.npz | 耗时 %.0fs"%(time.time()-t0))
