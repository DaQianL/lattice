# -*- coding: utf-8 -*-
"""
结构偏置注意力：有/无 f_k 偏置的对比实验。

模型（单头自注意力，最小实现）：
    E   = Embedding(X)                    (B,L,d)
    S   = Q·Kᵀ / √d                       (B,L,L)
    S  += λ · f_k(w_i, w_j)               仅 +bias 组，λ 可学习
    A   = softmax(S)  (padding 位置屏蔽)
    H   = A·V                             (B,L,d)
    h   = H 在最后有效位置
    ŷ   = Linear(h)                       预测后句首词

评估：留出集 top-1 准确率、困惑度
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
import os, sys, time
import numpy as np

BASE = ROOT
DATA = os.path.join(BASE, "data", "attn_bias.npz")


class SelfAttnLM:
    def __init__(self, V, d=64, use_bias=False, seed=0):
        rng = np.random.default_rng(seed)
        self.V, self.d, self.use_bias = V, d, use_bias
        self.emb = (rng.normal(0, 0.1, (V, d))).astype(np.float32)
        self.Wq = (rng.normal(0, np.sqrt(2.0 / d), (d, d))).astype(np.float32)
        self.Wk = (rng.normal(0, np.sqrt(2.0 / d), (d, d))).astype(np.float32)
        self.Wv = (rng.normal(0, np.sqrt(2.0 / d), (d, d))).astype(np.float32)
        self.out = (rng.normal(0, np.sqrt(2.0 / d), (d, V))).astype(np.float32)
        self.lam = np.array([0.5], dtype=np.float32) if use_bias else None
        self.params = ["emb", "Wq", "Wk", "Wv", "out"]

    def forward(self, X, M, Rb):
        E = self.emb[X]                                  # B,L,d
        Q = E @ self.Wq
        K = E @ self.Wk
        Vv = E @ self.Wv
        S = (Q @ K.transpose(0, 2, 1)) / np.sqrt(self.d)  # B,L,L
        if self.use_bias:
            S = S + self.lam[0] * Rb
        mask = M[:, None, :] < 0.5                       # B,1,L
        S = np.where(mask, -1e9, S)
        S = S - S.max(-1, keepdims=True)
        A = np.exp(S)
        A = A / (A.sum(-1, keepdims=True) + 1e-9)
        H = A @ Vv
        last = M.sum(1).astype(int) - 1
        h = H[np.arange(len(X)), last]                   # B,d
        logits = h @ self.out
        return logits, (E, Q, K, Vv, A, H, h)


def train(model, X, M, Rb, Y, epochs=8, lr=3e-3, bs=64, seed=0, log_every=200):
    rng = np.random.default_rng(seed)
    m = {k: np.zeros_like(getattr(model, k)) for k in model.params}
    v = {k: np.zeros_like(getattr(model, k)) for k in model.params}
    t = 0
    N = len(X)
    for ep in range(epochs):
        idx = rng.permutation(N)
        tot = 0.0; correct = 0
        for s in range(0, N, bs):
            bi = idx[s:s + bs]
            xb, mb, rb, yb = X[bi], M[bi], Rb[bi], Y[bi]
            logits, cache = model.forward(xb, mb, rb)
            E, Q, K, Vv, A, H, h = cache
            # softmax + CE
            lg = logits - logits.max(1, keepdims=True)
            p = np.exp(lg); p /= p.sum(1, keepdims=True)
            loss = -np.log(p[np.arange(len(bi)), yb] + 1e-9).mean()
            tot += loss * len(bi); correct += int((p.argmax(1) == yb).sum())

            # backward
            dlog = p.copy(); dlog[np.arange(len(bi)), yb] -= 1; dlog /= len(bi)
            dout = h.T @ dlog
            dh = dlog @ model.out.T                          # B,d
            last = mb.sum(1).astype(int) - 1
            dH = np.zeros_like(H)
            dH[np.arange(len(bi)), last] = dh
            dA = dH @ Vv.transpose(0, 2, 1)
            dVv = A.transpose(0, 2, 1) @ dH
            dS = A * (dA - (dA * A).sum(-1, keepdims=True))
            dS = np.where(mb[:, None, :] < 0.5, 0.0, dS)
            if model.use_bias:
                dlam = float((dS * rb).sum())
            dS /= np.sqrt(model.d)
            dQ = dS @ K
            dK = dS.transpose(0, 2, 1) @ Q
            dE = dQ @ model.Wq.T + dK @ model.Wk.T + dVv @ model.Wv.T
            dWq = E.reshape(-1, model.d).T @ dQ.reshape(-1, model.d)
            dWk = E.reshape(-1, model.d).T @ dK.reshape(-1, model.d)
            dWv = E.reshape(-1, model.d).T @ dVv.reshape(-1, model.d)
            demb = np.zeros_like(model.emb)
            np.add.at(demb, xb.reshape(-1), dE.reshape(-1, model.d))

            grads = {"emb": demb, "Wq": dWq, "Wk": dWk, "Wv": dWv, "out": dout}
            if model.use_bias:
                grads["lam"] = np.array([dlam], dtype=np.float32)

            t += 1
            for k in model.params:
                g = grads[k]
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g ** 2
                mh = m[k] / (1 - 0.9 ** t)
                vh = v[k] / (1 - 0.999 ** t)
                setattr(model, k, getattr(model, k) - lr * mh / (np.sqrt(vh) + 1e-8))
        if log_every and (ep + 1) % 2 == 0:
            print("    ep%d  loss %.4f  acc %.3f" % (ep + 1, tot / N, correct / N), flush=True)
    return model


def evaluate(model, X, M, Rb, Y):
    tot = 0.0; correct = 0
    for s in range(0, len(X), 128):
        xb, mb, rb, yb = X[s:s + 128], M[s:s + 128], Rb[s:s + 128], Y[s:s + 128]
        logits, _ = model.forward(xb, mb, rb)
        lg = logits - logits.max(1, keepdims=True)
        p = np.exp(lg); p /= p.sum(1, keepdims=True)
        tot += -np.log(p[np.arange(len(yb)), yb] + 1e-9).sum()
        correct += int((p.argmax(1) == yb).sum())
    return correct / len(Y), float(np.exp(tot / len(Y)))


def main():
    z = np.load(DATA, allow_pickle=True)
    X, M, Y, R = z["X"], z["M"], z["Y"], z["R"]
    V = len(z["vocab"])
    print("样本 %d  词表 %d  序列长 %d" % (len(X), V, X.shape[1]))

    # 预取 R[X]（B,L,L），只对非 pad 位置有意义
    print("预取关系矩阵切片…", flush=True)
    Rf = R.astype(np.float32).mean(-1)          # (V,V) 三类平均
    Rb_all = Rf[X]                              # (N,L,V) —— 太大，改为按 batch 取
    del Rb_all
    print("开始训练\n", flush=True)

    n = len(X)
    idx = np.random.default_rng(7).permutation(n)
    te = idx[:n // 5]
    tr = idx[n // 5:]

    def batch_R(bi):
        # (B,L,L): 每个位置的词与每个位置的词的关系分
        return Rf[X[bi][:, :, None], X[bi][:, None, :]]

    for tag, use_bias in (("baseline 无偏置", False), ("+bias 有偏置", True)):
        print("=== %s ===" % tag, flush=True)
        net = SelfAttnLM(V, d=64, use_bias=use_bias, seed=1)
        t0 = time.time()
        # 训练（分批取 R）
        rng = np.random.default_rng(1)
        m = {k: np.zeros_like(getattr(net, k)) for k in net.params}
        v = {k: np.zeros_like(getattr(net, k)) for k in net.params}
        tt = 0
        for ep in range(8):
            order = rng.permutation(tr)
            tot = 0.0; correct = 0
            for s in range(0, len(order), 64):
                bi = order[s:s + 64]
                xb, mb, yb = X[bi], M[bi], Y[bi]
                rb = Rf[X[bi][:, :, None], X[bi][:, None, :]] if use_bias else None
                logits, cache = net.forward(xb, mb, rb)
                E, Q, K, Vv, A, H, h = cache
                lg = logits - logits.max(1, keepdims=True)
                p = np.exp(lg); p /= p.sum(1, keepdims=True)
                loss = -np.log(p[np.arange(len(bi)), yb] + 1e-9).mean()
                tot += loss * len(bi); correct += int((p.argmax(1) == yb).sum())
                dlog = p.copy(); dlog[np.arange(len(bi)), yb] -= 1; dlog /= len(bi)
                dout = h.T @ dlog
                dh = dlog @ net.out.T
                last = mb.sum(1).astype(int) - 1
                dH = np.zeros_like(H); dH[np.arange(len(bi)), last] = dh
                dA = dH @ Vv.transpose(0, 2, 1)
                dVv = A.transpose(0, 2, 1) @ dH
                dS = A * (dA - (dA * A).sum(-1, keepdims=True))
                dS = np.where(mb[:, None, :] < 0.5, 0.0, dS)
                dlam = float((dS * rb).sum()) if use_bias else 0.0
                dS /= np.sqrt(net.d)
                dQ = dS @ K; dK = dS.transpose(0, 2, 1) @ Q
                dE = dQ @ net.Wq.T + dK @ net.Wk.T + dVv @ net.Wv.T
                dWq = E.reshape(-1, net.d).T @ dQ.reshape(-1, net.d)
                dWk = E.reshape(-1, net.d).T @ dK.reshape(-1, net.d)
                dWv = E.reshape(-1, net.d).T @ dVv.reshape(-1, net.d)
                demb = np.zeros_like(net.emb)
                np.add.at(demb, xb.reshape(-1), dE.reshape(-1, net.d))
                grads = {"emb": demb, "Wq": dWq, "Wk": dWk, "Wv": dWv, "out": dout}
                if use_bias:
                    grads["lam"] = np.array([dlam], dtype=np.float32)
                tt += 1
                for k in net.params:
                    g = grads[k]
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * g ** 2
                    mh = m[k] / (1 - 0.9 ** tt)
                    vh = v[k] / (1 - 0.999 ** tt)
                    setattr(net, k, getattr(net, k) - 3e-3 * mh / (np.sqrt(vh) + 1e-8))
            if (ep + 1) % 2 == 0:
                print("    ep%d  loss %.4f  acc %.3f" % (ep + 1, tot / len(order), correct / len(order)), flush=True)

        # 评估
        accs, ppls = [], []
        for s in range(0, len(te), 128):
            bi = te[s:s + 128]
            rb = Rf[X[bi][:, :, None], X[bi][:, None, :]] if use_bias else None
            logits, _ = net.forward(X[bi], M[bi], rb)
            lg = logits - logits.max(1, keepdims=True)
            p = np.exp(lg); p /= p.sum(1, keepdims=True)
            accs.append((p.argmax(1) == Y[bi]).sum())
            ppls.append(-np.log(p[np.arange(len(bi)), Y[bi]] + 1e-9).sum())
        acc = sum(accs) / len(te); ppl = float(np.exp(sum(ppls) / len(te)))
        lam = float(net.lam[0]) if use_bias else 0.0
        print("  → 留出准确率 %.3f  困惑度 %.2f  λ=%.3f  用时 %.0fs\n" % (acc, ppl, lam, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
