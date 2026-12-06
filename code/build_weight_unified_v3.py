# -*- coding: utf-8 -*-
"""全词表权重库：w_i,k = Σ_j max(0, f_k(i,j))（池化，只累正边）
输出 word_weights.npy (V,3) 和 word_weights.json（面板可查）
同时验证：对随机 1000 对，f_k == (∂w_i,k/∂v_j)·v_j + bias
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
import numpy as np, json, os, random, time

BASE=ROOT
t0=time.time()
z=np.load(os.path.join(BASE,"data","relfn_75_pred.npz"))
U,Vm,bc=z["U"],z["V"],z["b"]
Wp,bp,PC8,Xm,Xs=z["Wp"],z["bp"],z["PC8"],z["Xm"],z["Xs"]
meta=json.load(open(os.path.join(BASE,"data","word_vectors_meta.json"),encoding="utf-8"))
arr=np.load(os.path.join(BASE,"data","word_vectors.npy")).astype(np.float32)
SEM=np.load(os.path.join(BASE,"data","kg_sem_vec.npy")).astype(np.float32)
WORDS=meta["words"]; W={w:i for i,w in enumerate(WORDS)}
RELS=["因果","目的","承接"]

# 重建 75 维（含预测画像）
sem8=SEM@PC8; sem8=sem8/(np.linalg.norm(sem8,axis=1,keepdims=True)+1e-8)
BASE45=np.concatenate([arr,sem8],axis=1).astype(np.float32)
prof=np.clip(((BASE45-Xm)/Xs)@Wp+bp,0,None).astype(np.float32)
Vec=np.concatenate([BASE45,prof],axis=1).astype(np.float32)
V=len(WORDS); R=8
print("词表 %d × 75 维" % V, flush=True)

# 全部词对的打分矩阵（每类）：A_k = U_k Vm_kᵀ，score = (Uᵀ v_i)·(Vmᵀ v_j)
# 用矩阵乘一次算全表，避免 V² 循环
ProjU=[U[k].T@Vec.T for k in range(3)]   # (8,V) = Uᵀ v_i
ProjV=[Vm[k].T@Vec.T for k in range(3)]  # (8,V) = Vmᵀ v_j
Wmat=np.zeros((V,3),dtype=np.float32)
for k in range(3):
    S=ProjU[k].T@ProjV[k] + bc[k]        # 原始打分
    np.fill_diagonal(S,0)                # 排除自环
    mu=float(S.mean()); sd=float(S.std()) + 1e-8
    S=(S-mu)/sd                          # 类内标准化，三类同尺度
    np.maximum(S,0,out=S)                # 只累正边
    Wmat[:,k]=S.sum(1)
    print("  %s 打分矩阵 %.1f MB | 权重均值 %.3f" % (RELS[k],S.nbytes/1048576,Wmat[:,k].mean()), flush=True)
    del S

# 句内归一用：存原始池化值 + 归一版（每词三类和为1，便于当特征）
Wsum=Wmat.sum(1,keepdims=True); Wsum[Wsum==0]=1
Wnorm=Wmat/Wsum
np.save(os.path.join(BASE,"data","word_weights_v3.npy"),Wmat)
np.save(os.path.join(BASE,"data","word_weights_v3_norm.npy"),Wnorm)

# JSON 查询表（面板/下游用）
freqs=meta["freqs"]
order=np.argsort(-np.array(freqs))[:5000]
lookup={WORDS[i]:{"freq":freqs[i],
                  "w":[round(float(x),4) for x in Wmat[i]],
                  "p":[round(float(x),4) for x in Wnorm[i]]} for i in order}
json.dump({"relations":RELS,"dim":3,"normalize":"row_sum_of_3",
           "vectors":lookup},
          open(os.path.join(BASE,"data","word_weights_v3.json"),"w",encoding="utf-8"),ensure_ascii=False)
print("权重库已存 | %.0fs" % (time.time()-t0), flush=True)

# 验证等式（随机1000对）
rng=random.Random(11); errs={k:[] for k in range(3)}
for _ in range(1000):
    i,j=rng.sample(range(V),2)
    for k in range(3):
        grad=Vm[k]@(U[k].T@Vec[i])
        rec=float(grad@Vec[j])+float(bc[k])
        true=float(ProjU[k][:,i]@ProjV[k][:,j])+float(bc[k])
        errs[k].append(abs(rec-true))
print("等式验证:", {RELS[k]:"%.1e"%np.mean(errs[k]) for k in range(3)}, flush=True)

# 抽查高频词权重
idx={w:i for i,w in enumerate(WORDS)}
print("\n抽查（原池化值 / 归一占比）:")
for w in ["he","yesterday","say","money","rain","flood","god","the","because","government"]:
    if w not in idx: continue
    i=idx[w]
    print("  %-12s %s | %s" % (w, np.round(Wmat[i],2), np.round(Wnorm[i],2)))
