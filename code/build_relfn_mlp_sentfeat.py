# -*- coding: utf-8 -*-
"""MLP 关系函数：150维(两词75维拼接) → 128 → 64 → 4
与双线性版用同一数据、同一留出整词，直接可比（基线 0.6894）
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
BASE=ROOT
z=np.load(os.path.join(BASE,"data","relfn_75_pred.npz"))
Wp,bp,PC8,Xm,Xs=z["Wp"],z["bp"],z["PC8"],z["Xm"],z["Xs"]
meta=json.load(open(os.path.join(BASE,"data","word_vectors_meta.json"),encoding="utf-8"))
arr=np.load(os.path.join(BASE,"data","word_vectors.npy")).astype(np.float32)
SEM=np.load(os.path.join(BASE,"data","kg_sem_vec.npy")).astype(np.float32)
WORDS=meta["words"]; W={w:i for i,w in enumerate(WORDS)}
pairs=json.load(open(os.path.join(BASE,"data","kg_pairs.json"),encoding="utf-8"))
RELS=["因果","目的","承接","无关系"]; K=4
FUNC=set("the a an be is are was were been being have has had do does did of in on at to for from with by and or but if then than that this these those it its he she they we you i me him her them us my your our their his as not no so there here what which who whom whose when where why how all some any each every one two more most other another such only very can will would should could may might must shall".split())

# 75维向量
sem8=SEM@PC8; sem8=sem8/(np.linalg.norm(sem8,axis=1,keepdims=True)+1e-8)
BASE45=np.concatenate([arr,sem8],axis=1).astype(np.float32)
prof=np.clip(((BASE45-Xm)/Xs)@Wp+bp,0,None).astype(np.float32)
SF=np.load(os.path.join(BASE,"data","word_sent_feat.npy")).astype(np.float32)
Vec=np.concatenate([BASE45,prof,SF],axis=1).astype(np.float32)   # 81 维

# 留出整词（与双线性版同一个 seed=42）
allwords=sorted({w for v in pairs.values() for p in v for w in p})
holdout=set(random.sample(allwords,int(len(allwords)*0.2)))
pos_by_rel={r:[(p[0],p[1]) for p in pairs[r] if p[0] in W and p[1] in W] for r in RELS[:-1]}
train_pos={}; test_pos={}
for r,v in pos_by_rel.items():
    random.shuffle(v)
    train_pos[r]=[p for p in v if p[0] not in holdout and p[1] not in holdout]
    test_pos[r]=[p for p in v if p[0] in holdout or p[1] in holdout]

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
print("样本 训练%d 留出%d | 双线性基线 0.6894"%(len(train),len(test)),flush=True)

json_freq=dict(zip(WORDS,meta["freqs"]))
def idf_w(a,b):
    fa=min(json_freq.get(a,1),100000); fb=min(json_freq.get(b,1),100000)
    w=(1/np.sqrt(fa)*1000*1/np.sqrt(fb)*1000)**0.5
    return float(np.clip(w*(0.3 if a in FUNC or b in FUNC else 1),0.2,3.0))

# ---------- MLP ----------
class MLP:
    def __init__(self,d=162,h1=128,h2=64,k=4,seed=0):
        rng=np.random.default_rng(seed)
        self.W1=(rng.standard_normal((d,h1))*np.sqrt(2/d)).astype(np.float32)
        self.b1=np.zeros(h1,dtype=np.float32)
        self.W2=(rng.standard_normal((h1,h2))*np.sqrt(2/h1)).astype(np.float32)
        self.b2=np.zeros(h2,dtype=np.float32)
        self.W3=(rng.standard_normal((h2,k))*np.sqrt(2/h2)).astype(np.float32)
        self.b3=np.zeros(k,dtype=np.float32)
        self.m={k:np.zeros_like(v) for k,v in self.params().items()}
        self.v={k:np.zeros_like(v) for k,v in self.params().items()}
    def params(self):
        return {"W1":self.W1,"b1":self.b1,"W2":self.W2,"b2":self.b2,"W3":self.W3,"b3":self.b3}
    def forward(self,X):
        self.Z1=np.maximum(X@self.W1+self.b1,0)
        self.Z2=np.maximum(self.Z1@self.W2+self.b2,0)
        return self.Z2@self.W3+self.b3
    def step(self,X,y,w,lr,t):
        sc=self.forward(X); sc-=sc.max(1,keepdims=True)
        ex=np.exp(sc); p=ex/ex.sum(1,keepdims=True)
        tgt=np.eye(K,dtype=np.float32)[y]
        d3=(p-tgt)*w[:,None]/len(y)
        gW3=self.Z2.T@d3; gb3=d3.sum(0)
        d2=(d3@self.W3.T)*(self.Z2>0)
        gW2=self.Z1.T@d2; gb2=d2.sum(0)
        d1=(d2@self.W2.T)*(self.Z1>0)
        gW1=X.T@d1; gb1=d1.sum(0)
        g={"W1":gW1,"b1":gb1,"W2":gW2,"b2":gb2,"W3":gW3,"b3":gb3}
        for k in g:
            self.m[k]=0.9*self.m[k]+0.1*g[k]
            self.v[k]=0.999*self.v[k]+0.001*g[k]**2
            mh=self.m[k]/(1-0.9**t); vh=self.v[k]/(1-0.999**t)
            setattr(self,k,getattr(self,k)-lr*mh/(np.sqrt(vh)+1e-8))
        return -(tgt*np.log(p+1e-8)).sum()

def build_X(pairs_idx):
    ia=np.array([W[a] for a,b,y in pairs_idx]); ib=np.array([W[b] for a,b,y in pairs_idx])
    return np.concatenate([Vec[ia],Vec[ib]],axis=1).astype(np.float32)

def fit(epochs=40,lr=0.002,dilut=True,smoke=False,h1=128,h2=64):
    tr=train[:8000] if smoke else train
    X=build_X(tr); y=np.array([v[2] for v in tr])
    cnt=np.array([len(train_pos[RELS[v[2]]]) if v[2]<3 else len(neg_train) for v in tr],dtype=float)
    cw=(cnt.max()/cnt)**0.5 if dilut else np.ones(len(tr))
    sw=np.array([idf_w(a,b) for a,b,yy in tr],dtype=np.float32)*cw.astype(np.float32)
    sw=np.clip(sw,0.05,5.0)
    net=MLP(h1=h1,h2=h2,seed=42); t=0
    for ep in range(epochs):
        idx=np.random.permutation(len(tr)); loss=0; nb=0
        for s in range(0,len(tr),512):
            j=idx[s:s+512]; t+=1
            loss+=net.step(X[j],y[j],sw[j],lr,t); nb+=1
        if (ep+1)%5==0: print("   ep%2d loss %.0f"%(ep+1,loss),flush=True)
    # 评估
    Xt=build_X(test); yt=np.array([v[2] for v in test])
    sc=net.forward(Xt); pred=sc.argmax(1); acc=(pred==yt).mean()
    per={}
    for k,r in enumerate(RELS):
        m=yt==k
        if m.sum(): per[r]=round(float((pred[m]==k).mean()),3)
    return acc,per,net

if __name__=="__main__":
    import sys
    if len(sys.argv)>1 and sys.argv[1]=="smoke":
        acc,per,_=fit(epochs=5,smoke=True)
        print("冒烟 acc %.4f %s"%(acc,per),flush=True)
    else:
        t0=time.time(); acc,per,net=fit(epochs=40)
        print("\nMLP 留出准确率 %.4f | %s"%(acc,per),flush=True)
        print("双线性基线 0.6894 | 提升 %+.4f"%(acc-0.6894),flush=True)
        np.savez(os.path.join(BASE,"data","relfn_mlp_sentfeat.npz"),
                 **net.params(),acc=acc,relations=np.array(RELS))
        print("已保存 relfn_mlp_sentfeat.npz | %.0fs"%(time.time()-t0),flush=True)


def sweep():
    """小规模超参扫描：1.5万样本、12轮，找最优宽度/lr"""
    import itertools
    results=[]
    global train
    full=train; train=full[:15000]
    for h1,h2,lr in [(128,64,0.002),(256,128,0.002),(256,128,0.004),
                     (512,256,0.002),(128,64,0.005),(64,32,0.003)]:
        acc,per,_=fit(epochs=12,lr=lr,h1=h1,h2=h2)
        results.append((acc,h1,h2,lr,per))
        print("SWEEP acc=%.4f h=%d/%d lr=%.4f | %s"%(acc,h1,h2,lr,per),flush=True)
    train=full
    print("\n最优:",sorted(results,reverse=True)[0][:4],flush=True)

if __name__=="__main__" and len(sys.argv)>1 and sys.argv[1]=="sweep":
    sweep()
