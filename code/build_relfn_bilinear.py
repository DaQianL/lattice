# -*- coding: utf-8 -*-
"""
双线性关系函数拟合：s_k(i,j) = v_i^T A_k v_j, A_k = U_k V_k^T (低秩 r)
- 逐个试 8 种 37维特征子集
- 加权稀释：类别平衡 + IDF(功能词降权)
- 留出整词 20% 测泛化
- 输出每类的 A 矩阵稀疏度 + 最大元素(可解释性)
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
import numpy as np, json, random, time, sys, os

np.random.seed(42)
random.seed(42)

BASE = ROOT
arr = np.load(os.path.join(BASE, "data", "word_vectors.npy")).astype(np.float32)
meta = json.load(open(os.path.join(BASE, "data", "word_vectors_meta.json"), encoding="utf-8"))
DIMS = meta["dims"]
SEM = np.load(os.path.join(BASE, "data", "kg_sem_vec.npy"))  # (V,300)
WORDS = meta["words"]
W = {w: i for i, w in enumerate(WORDS)}
freqs = np.array(meta["freqs"], dtype=np.float64)
pairs = json.load(open(os.path.join(BASE, "data", "kg_pairs.json"), encoding="utf-8"))

RELS = ["因果", "目的", "承接", "无关系"]
K = len(RELS)
R = 8

# 功能词（IDF 降权用）
FUNC = set("the a an be is are was were been being have has had do does did of in on at to for from with by and or but if then than that this these those it its he she they we you i me him her them us my your our their his its as not no so there here what which who whom whose when where why how all some any each every one two more most other another such only very can will would should could may might must shall".split())

FEATSETS = {
    "all37": list(range(37)),
    "role18": list(range(18)),
    "pos8": list(range(18, 26)),
    "morph11": list(range(26, 37)),
    "role+pos": list(range(26)),
    "role+morph": list(range(18)) + list(range(26, 37)),
    "pos+morph": list(range(18, 37)),
    "handpick": [0, 1, 2, 4, 5, 6, 7, 8, 11, 12, 15, 16, 17, 18, 19, 20, 21, 26, 27, 28, 29],
    "sem300": list(range(-300, 0)),
    "all37+sem50": list(range(37)) + list(range(-50, 0)),
    "role18+sem50": list(range(18)) + list(range(-50, 0)),
}

# ---------- 构造数据集（留出整词） ----------
allwords = sorted({w for v in pairs.values() for p in v for w in p})
holdout = set(random.sample(allwords, int(len(allwords) * 0.2)))

pos_by_rel = {}
for rel in RELS[:-1]:
    pos_by_rel[rel] = [(p[0], p[1]) for p in pairs[rel] if p[0] in W and p[1] in W]

# 保留全部正样本；类别权重在 idf_w 里按类降权（ dilute ）
train_pos, test_pos = {}, {}
for rel, v in pos_by_rel.items():
    random.shuffle(v)
    tr = [p for p in v if p[0] not in holdout and p[1] not in holdout]
    te = [p for p in v if p[0] in holdout or p[1] in holdout]
    train_pos[rel] = tr
    test_pos[rel] = te
    print("[%s] 训练正 %d | 留出正 %d" % (rel, len(tr), len(te)))
min_pos = min(len(v) for v in train_pos.values())

# 负样本：随机词对，不在任何正样本里；训练用非 holdout 词，测试用含 holdout 词
pos_set = set(p for v in pos_by_rel.values() for p in v)
nonhold = [w for w in allwords if w not in holdout]
N_NEG_TRAIN = sum(len(v) for v in train_pos.values())
N_NEG_TEST = sum(len(v) for v in test_pos.values())

def gen_neg(pool, n, exclude):
    out, seen = [], set()
    while len(out) < n:
        a = random.choice(pool); b = random.choice(pool)
        if a == b or (a, b) in exclude or (b, a) in exclude:
            continue
        if (a, b) in seen:
            continue
        seen.add((a, b)); out.append((a, b))
    return out

neg_train = gen_neg(nonhold, N_NEG_TRAIN, pos_set)
neg_test = gen_neg(allwords, N_NEG_TEST, pos_set)

# 训练集：每类平衡正样本 + 公共负样本（稀释到与单类正样本相同量）
train = []
for rel in RELS[:-1]:
    for a, b in train_pos[rel]:
        train.append((a, b, RELS.index(rel), 1.0))
# 负样本按类平分，避免无关系类过多
for a, b in neg_train:
    train.append((a, b, 3, 1.0))
random.shuffle(train)

test = []
for rel in RELS[:-1]:
    for a, b in test_pos[rel]:
        test.append((a, b, RELS.index(rel)))
for a, b in neg_test:
    test.append((a, b, 3))
print("训练样本 %d | 留出样本 %d | 留出词 %d" % (len(train), len(test), len(holdout)))

# ---------- 训练 ----------
def idf_w(a, b):
    """功能词对降权；低频词对加权"""
    fa = min(freqs[W[a]], 100000); fb = min(freqs[W[b]], 100000)
    wa = 1.0 / np.sqrt(fa) * 1000
    wb = 1.0 / np.sqrt(fb) * 1000
    w = (wa * wb) ** 0.5
    pen = 0.3 if (a in FUNC or b in FUNC) else 1.0
    return float(np.clip(w * pen, 0.2, 3.0))

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def fit(dimsel, epochs=80, lr=0.2, l1=0.0001, dilut=True):
    d = len(dimsel)
    if dimsel and dimsel[0] < 0:
        Vi = SEM[:, [i + 300 for i in dimsel]]
    elif len(dimsel) > 37 or (len(dimsel) > 0 and any(i < 0 for i in dimsel)):
        role = [i for i in dimsel if i >= 0]
        sem = [i + 300 for i in dimsel if i < 0]
        Vi = np.concatenate([arr[:, role], SEM[:, sem]], axis=1)
    else:
        Vi = arr[:, dimsel]  # (V,d)
    U = np.random.randn(K, d, R).astype(np.float32) * 0.5
    Vm = np.random.randn(K, d, R).astype(np.float32) * 0.5
    bc = np.zeros(K, dtype=np.float32)
    ia = np.array([W[a] for a, b, y, w in train])
    ib = np.array([W[b] for a, b, y, w in train])
    yy = np.array([y for a, b, y, w in train])
    cnt = np.array([len(train_pos[RELS[y]]) if y < 3 else len(neg_train) for a, b, y, w in train], dtype=np.float64)
    maxc = cnt.max()
    cw = (maxc / cnt) ** 0.5 if dilut else np.ones(len(train))
    sw = np.array([idf_w(a, b) if dilut else 1.0 for a, b, y, w in train], dtype=np.float32) * cw.astype(np.float32)
    sw = np.clip(sw, 0.05, 5.0)

    X = Vi[ia]  # (N,d)
    Z = Vi[ib]
    n = len(train)
    for ep in range(epochs):
        cur_lr = lr * (0.9 ** (ep // 10))
        idx = np.random.permutation(n)
        tot_loss = 0.0
        for s in range(0, n, 2048):
            j = idx[s:s+2048]
            x, z = X[j], Z[j]
            sc = np.zeros((len(j), K), dtype=np.float32)
            xs = {}; zs = {}
            for k in range(K):
                xk = x @ U[k]; zk = z @ Vm[k]
                xs[k] = xk; zs[k] = zk
                sc[:, k] = (xk * zk).sum(1) + bc[k]
            sc -= sc.max(1, keepdims=True)
            ex = np.exp(sc); p = ex / ex.sum(1, keepdims=True)
            target = np.eye(K, dtype=np.float32)[yy[j]]
            tot_loss += -(target * np.log(p + 1e-8)).sum()
            for k in range(K):
                delta = p[:, k] - target[:, k]
                delta = delta * sw[j]
                gU = x.T @ (delta[:, None] * zs[k]) / len(j)
                gV = z.T @ (delta[:, None] * xs[k]) / len(j)
                U[k] -= cur_lr * (gU + l1 * np.sign(U[k]))
                Vm[k] -= cur_lr * (gV + l1 * np.sign(Vm[k]))
                bc[k] -= cur_lr * delta.mean()
        if (ep + 1) % 10 == 0:
            print("    ep%2d loss %.1f" % (ep + 1, tot_loss), flush=True)

    # 评估（留出整词）
    ia2 = np.array([W[a] for a, b, y in test if a in W])
    ib2 = np.array([W[b] for a, b, y in test if a in W])
    yy2 = np.array([y for a, b, y in test if a in W])
    x2, z2 = Vi[ia2], Vi[ib2]
    sc2 = np.zeros((len(yy2), K), dtype=np.float32)
    for k in range(K):
        sc2[:, k] = ((x2 @ U[k]) * (z2 @ Vm[k])).sum(1) + bc[k]
    pred = sc2.argmax(1)
    acc = (pred == yy2).mean()

    # 每类准确率
    per = {}
    for k, rel in enumerate(RELS):
        m = yy2 == k
        if m.sum():
            per[rel] = round(float((pred[m] == k).mean()), 3)

    # A 矩阵稀疏度 + 最大元素（可解释性）
    A = np.einsum("kir,kjr->kij", U, Vm)  # (K,d,d)
    detail = {}
    for k, rel in enumerate(RELS[:-1]):
        ak = A[k]
        nz = int((np.abs(ak) > 0.05 * np.abs(ak).max()).sum())
        flat = np.argsort(-np.abs(ak).ravel())[:4]
        tops = []
        for f in flat:
            i, j = divmod(int(f), d)
            ni = DIMS[dimsel[i]] if dimsel[i] >= 0 else "sem%d" % (dimsel[i]+300)
            nj = DIMS[dimsel[j]] if dimsel[j] >= 0 else "sem%d" % (dimsel[j]+300)
            tops.append("%s×%s=%.2f" % (ni, nj, ak[i, j]))
        detail[rel] = {"nz": nz, "top": tops}

    return acc, per, detail, (U, Vm, bc, dimsel)

# ---------- 逐个试 ----------
if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    results = {}
    names = [only] if only else list(FEATSETS.keys())
    t0 = time.time()
    for name in names:
        print("\n=== 特征集 %s (%d 维) ===" % (name, len(FEATSETS[name])), flush=True)
        acc, per, detail, params = fit(FEATSETS[name])
        results[name] = {"acc": acc, "per": per, "detail": detail}
        print("  留出准确率 %.4f | 各类 %s" % (acc, per), flush=True)
        for rel, dd in detail.items():
            print("    %s 非空格 %d | top: %s" % (rel, dd["nz"], "  ".join(dd["top"])), flush=True)
    print("\n=== 汇总（%.0fs）===" % (time.time() - t0), flush=True)
    for name, r in sorted(results.items(), key=lambda x: -x[1]["acc"]):
        print("  %-12s acc %.4f | %s" % (name, r["acc"], r["per"]), flush=True)
    json.dump(results, open(os.path.join(BASE, "data", "relfn_bilinear_results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("结果已存 relfn_bilinear_results.json", flush=True)


def save_best(name="all37"):
    acc, per, detail, (U, Vm, bc, dimsel) = fit(FEATSETS[name])
    np.savez(os.path.join(BASE, "data", "relfn_bilinear_best.npz"),
             U=U, V=Vm, b=bc, dimsel=np.array(dimsel), acc=acc,
             relations=np.array(RELS))
    print("已保存 %s acc=%.4f" % (name, acc), flush=True)

if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "save":
    save_best(sys.argv[1])
