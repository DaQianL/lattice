# -*- coding: utf-8 -*-
"""
骨架演化：MLP 分类器训练与评估。

输入  data/skel_pairs.npz（prep_skel_pairs.py 产出）
任务  前句特征 → 后句主关系类型（7 类）
模型  54 维 → 64 → 7，softmax + 交叉熵，numpy 手写
评估  5 折交叉验证，准确率 + macro F1，对比「最常见类」基线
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
import os, sys
import numpy as np

BASE = ROOT
DATA = os.path.join(BASE, "data", "skel_pairs.npz")
if len(sys.argv) > 1:
    DATA = sys.argv[1]


class MLPClf:
    def __init__(self, d_in, d_h, n_cls, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.normal(0, np.sqrt(2.0 / d_in), (d_in, d_h))).astype(np.float32)
        self.b1 = np.zeros(d_h, dtype=np.float32)
        self.W2 = (rng.normal(0, np.sqrt(2.0 / d_h), (d_h, n_cls))).astype(np.float32)
        self.b2 = np.zeros(n_cls, dtype=np.float32)

    def forward(self, X):
        self.X = X
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(self.z1, 0)
        logits = self.a1 @ self.W2 + self.b2
        logits -= logits.max(1, keepdims=True)
        e = np.exp(logits)
        self.p = e / e.sum(1, keepdims=True)
        return self.p

    def train(self, X, Y, n_cls, epochs=120, lr=2e-3, l2=1e-3, bs=128, seed=0):
        rng = np.random.default_rng(seed)
        params = {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(val) for k, val in params.items()}
        t = 0
        idx = np.arange(len(X))
        # 类别权重（缓解不平衡）
        cnt = np.bincount(Y, minlength=n_cls).astype(np.float32) + 1
        cw = (cnt.sum() / (n_cls * cnt))
        for ep in range(epochs):
            rng.shuffle(idx)
            for s in range(0, len(X), bs):
                bi = idx[s:s + bs]
                xb, yb = X[bi], Y[bi]
                p = self.forward(xb)
                d = p.copy()
                d[np.arange(len(bi)), yb] -= 1.0
                d *= cw[yb][:, None]
                d /= len(bi)
                gW2 = self.a1.T @ d + l2 * self.W2
                gb2 = d.sum(0)
                d1 = (d @ self.W2.T) * (self.z1 > 0)
                gW1 = xb.T @ d1 + l2 * self.W1
                gb1 = d1.sum(0)
                t += 1
                for k, gk in (("W1", gW1), ("b1", gb1), ("W2", gW2), ("b2", gb2)):
                    m[k] = 0.9 * m[k] + 0.1 * gk
                    v[k] = 0.999 * v[k] + 0.001 * gk ** 2
                    mh = m[k] / (1 - 0.9 ** t)
                    vh = v[k] / (1 - 0.999 ** t)
                    setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + 1e-8))

    def predict(self, X):
        return self.forward(X).argmax(1)


def macro_f1(y_true, y_pred, n_cls):
    fs = []
    for c in range(n_cls):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        if tp + fn == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0
        r = tp / (tp + fn)
        fs.append(2 * p * r / (p + r) if p + r else 0)
    return float(np.mean(fs)) if fs else 0.0


def main():
    z = np.load(DATA, allow_pickle=True)
    X, Y = z["X"], z["Y"]
    TYPES = list(z["types"])
    n_cls = len(TYPES)
    print("样本 %d，特征 %d 维，类别 %d" % (X.shape[0], X.shape[1], n_cls))
    import collections
    c = collections.Counter(Y.tolist())
    print("分布：" + "  ".join("%s:%d" % (TYPES[i], c[i]) for i in range(n_cls) if c[i]))

    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd

    # 基线：永远猜最常见类
    top = c.most_common(1)[0][0]
    base_acc = c[top] / len(Y)
    print("\n基线（永远猜「%s」）准确率 = %.1f%%" % (TYPES[top], 100 * base_acc))
    print("随机猜 = %.1f%%\n" % (100.0 / len([i for i in range(n_cls) if c[i]])))

    # 5 折
    rng = np.random.default_rng(7)
    idx = rng.permutation(len(Y))
    folds = np.array_split(idx, 5)
    accs, f1s = [], []
    for k in range(5):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        net = MLPClf(X.shape[1], 64, n_cls, seed=k)
        net.train(Xn[tr], Y[tr], n_cls, epochs=100, seed=k)
        pred = net.predict(Xn[te])
        acc = float((pred == Y[te]).mean())
        f1 = macro_f1(Y[te], pred, n_cls)
        accs.append(acc); f1s.append(f1)
        print("  折%d  准确率 %.3f  macroF1 %.3f" % (k + 1, acc, f1))

    print("\n平均准确率 = %.3f ± %.3f" % (np.mean(accs), np.std(accs)))
    print("平均 macroF1 = %.3f" % np.mean(f1s))
    print("基线准确率 = %.3f" % base_acc)
    lift = np.mean(accs) - base_acc
    print("相对基线 %+.3f" % lift)
    if lift > 0.05:
        print("\n结论：有信号，骨架演化可学")
    elif lift > 0.0:
        print("\n结论：信号很弱，可能只学到类别分布")
    else:
        print("\n结论：无信号，前句特征预测不了后句关系")


if __name__ == "__main__":
    main()
