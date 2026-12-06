# -*- coding: utf-8 -*-
"""为每个词统计"句子级画像"，作为 MLP 的整句特征
特征（每个词 6 维）：
 0 平均所在句长（归一化）
 1 长句比例（句长>15）
 2 短句比例（句长<8）
 3 句首出现比例
 4 句尾出现比例
 5 平均相对位置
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
import numpy as np, json, os, glob, re, time

BASE=ROOT
meta=json.load(open(os.path.join(BASE,"data","word_vectors_meta.json"),encoding="utf-8"))
WORDS=meta["words"]; W={w:i for i,w in enumerate(WORDS)}
V=len(WORDS)

cnt=np.zeros(V,dtype=np.float64)
sum_len=np.zeros(V,dtype=np.float64)
long_c=np.zeros(V,dtype=np.float64)
short_c=np.zeros(V,dtype=np.float64)
head_c=np.zeros(V,dtype=np.float64)
tail_c=np.zeros(V,dtype=np.float64)
pos_sum=np.zeros(V,dtype=np.float64)

DIRS=[LPATH("data", "corpus"),LPATH("data", "corpus2"),LPATH("data", "corpus3"),
      LPATH("data", "corpus4"),LPATH("data", "corpus5")]
SENT_SPLIT=re.compile(r'(?<=[.!?])\s+')
t0=time.time(); n_sent=0
for d in DIRS:
    if not os.path.isdir(d): continue
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".txt"): continue
        p=os.path.join(d,fn)
        try: txt=open(p,encoding="utf-8",errors="ignore").read()
        except: continue
        txt=txt[:1500000]
        for sent in SENT_SPLIT.split(txt):
            toks=[t.lower().strip(".,!?;:\"'()") for t in sent.split()]
            toks=[t for t in toks if t and t.isalpha()]
            L=len(toks)
            if L<2: continue
            n_sent+=1
            for k,w in enumerate(toks):
                i=W.get(w)
                if i is None: continue
                cnt[i]+=1; sum_len[i]+=L
                if L>15: long_c[i]+=1
                if L<8: short_c[i]+=1
                if k==0: head_c[i]+=1
                if k==L-1: tail_c[i]+=1
                pos_sum[i]+=k/(L-1)
    print("完成",d,"| 句",n_sent,"| %.0fs"%(time.time()-t0),flush=True)

ok=cnt>0
feat=np.zeros((V,6),dtype=np.float32)
feat[ok,0]=np.clip(sum_len[ok]/cnt[ok]/40.0,0,1)      # 平均句长/40
feat[ok,1]=long_c[ok]/cnt[ok]                          # 长句比例
feat[ok,2]=short_c[ok]/cnt[ok]                         # 短句比例
feat[ok,3]=head_c[ok]/cnt[ok]                          # 句首比例
feat[ok,4]=tail_c[ok]/cnt[ok]                          # 句尾比例
feat[ok,5]=pos_sum[ok]/cnt[ok]                         # 平均相对位置
np.save(os.path.join(BASE,"data","word_sent_feat.npy"),feat)
print("句子级画像: %d/%d 词有值 | 句数 %d | %.0fs"%(int(ok.sum()),V,n_sent,time.time()-t0))
for w in ["because","yesterday","the","rain","he","however"]:
    i=W.get(w)
    if i: print("  %-10s %s"%(w,np.round(feat[i],3)))
