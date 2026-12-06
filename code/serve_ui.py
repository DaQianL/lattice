# -*- coding: utf-8 -*-
"""
Lattice 交互面板后端。

启动：
    python serve_ui.py            # 默认 8770
    python serve_ui.py 8780

打开 http://127.0.0.1:8770

接口：
    GET  /              返回 view10.html
    POST /api/analyze   {"text": "..."} -> 骨架 + 词权重 + 关系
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
import json, os, sys, threading
from http.server import HTTPServer, BaseHTTPRequestHandler

BASE = ROOT
sys.path.insert(0, BASE)

import numpy as np
from analyze_sentence_mlp import nlp
from skeleton import build as build_skeleton, to_prompt
from train_seed import featurize, ridge, IDF, WIDX

SEED = os.path.join(BASE, "data", "wordimp", "seed_news_10.json")
HTML = os.path.join(BASE, "experiments", "view10.html")

ROLE_CN = {
    "SUBJ": "主语", "PRED": "谓语", "OBJ": "宾语", "MOD": "定语", "ADV": "状语",
    "COMP": "补语", "CLAUSE": "从句", "CONN": "连词", "PREP": "介词",
    "AUX": "助动词", "DET": "冠词", "PUNCT": "标点", "OTHER": "其他",
}


def train_model():
    """用 10 段多人标注新闻拟合词重要性模型（24 维特征）"""
    d = json.load(open(SEED, encoding="utf-8"))
    feats, ys = [], []
    for k, v in d.items():
        imp = set(v["important"])
        y = np.array([1.0 if i in imp else 0.0 for i in range(len(v["tokens"]))])
        X, _ = featurize(v["tokens"], y)
        feats.append(X); ys.append(y)
    allX = np.concatenate(feats); ally = np.concatenate(ys)
    mu = allX.mean(0); sd = allX.std(0) + 1e-6
    Xn = (allX - mu) / sd
    beta = ridge(Xn, ally, lam=5.0)
    return beta, mu, sd, len(ally)


print("训练词重要性模型…", flush=True)
BETA, MU, SD, NSAMP = train_model()
print("模型就绪：%d 个词样本，%d 个参数" % (NSAMP, len(BETA)), flush=True)


def analyze_text(text):
    text = (text or "").strip()
    if not text:
        return {"error": "空输入"}

    sk = build_skeleton(text, verbose=False)
    if sk is None:
        return {"error": "无法解析（没有识别到英文单词？）"}

    doc = nlp(text)
    toks = [t for t in doc if t.is_alpha and not t.is_space]
    words = [t.text for t in toks]

    # ---- 信息权重：规则版 ----
    # 角色先验 × 词频修正 × 代词降权
    # 不用训练出来的 β：10 段 529 词训 23 维，系数过拟合（学出"主语比谓语重要"）
    from role_matrix import DEP2ROLE
    ROLE_W = {"SUBJ": 0.75, "PRED": 1.00, "OBJ": 0.90, "COMP": 0.80,
              "ADV": 0.55, "MOD": 0.45, "CLAUSE": 0.65, "CONN": 0.20,
              "PREP": 0.10, "AUX": 0.10, "DET": 0.05, "PUNCT": 0.00,
              "OTHER": 0.20}
    idf_z_all = (IDF - IDF.mean()) / (IDF.std() + 1e-9)

    raw = []
    for t in toks:
        role = DEP2ROLE.get(t.dep_, "OTHER")
        base = float(ROLE_W.get(role, 0.2))
        # 动词不按词频惩罚：高频动词（close/say/make）照样承载核心事件
        if t.pos_ not in ("VERB", "AUX"):
            k = WIDX.get(t.lemma_.lower())
            z = float(idf_z_all[k]) if k is not None else 1.5
            z = max(-3.0, min(3.0, z))
            base *= max(0.70, min(1.30, 1.0 + 0.15 * z))   # 窄幅修正，避免压死高频实体
        if t.pos_ == "PRON":
            base *= 0.40                  # 代词是旧信息，降权
        if t.pos_ in ("DET", "ADP") and t.dep_ != "prt":
            base *= 0.6                   # 冠词/介词降权（动词小品词 out/up 不降）
        raw.append(base)

    pred = np.array(raw, dtype=float)
    if pred.max() > pred.min():
        norm = (pred - pred.min()) / (pred.max() - pred.min())
    else:
        norm = np.zeros_like(pred)

    rows = []
    for i, t in enumerate(toks):
        role = DEP2ROLE.get(t.dep_, "OTHER")
        rows.append({
            "w": t.text,
            "lemma": t.lemma_,
            "pos": t.pos_,
            "dep": t.dep_,
            "role": role,
            "role_cn": ROLE_CN.get(role, "其他"),
            "score": round(float(norm[i]), 4),
            "raw": round(float(pred[i]), 4),
            "idx": i,
        })

    # 必保词：区间中心词 + 连接词 + 核心论元（主语/宾语），否则压缩后不成句
    must = set()
    for nd in sk["nodes"]:
        must.add(nd["head"].lower())
    for e in sk["edges"]:
        if e.get("conn"):
            must.add(e["conn"].lower())
    for t in toks:
        # 代词不算必保：it/he/we/them 是旧信息，省掉不影响骨架
        if t.pos_ == "PRON":
            continue
        if t.dep_ in ("nsubj", "nsubjpass", "csubj", "obj", "dobj", "iobj", "attr", "oprd"):
            must.add(t.text.lower())
    for r in rows:
        r["must"] = r["w"].lower() in must

    # 多档压缩：必保优先，其余按权重补足，最后按原顺序输出
    tok_pos = {t.i: k for k, t in enumerate(toks)}

    def close_deps(keep_idx):
        """依存闭包：head 被删掉的修饰词也删掉，避免 'carrying done' 这种悬空碎片"""
        KEEP_INDEP = ("nsubj", "nsubjpass", "csubj", "obj", "dobj", "iobj",
                      "attr", "oprd", "ROOT", "conj", "cc", "mark")
        changed = True
        while changed:
            changed = False
            for i in list(keep_idx):
                t = toks[i]
                if t.head.i == t.i:
                    continue
                hi = tok_pos.get(t.head.i)
                if hi is None:
                    continue
                if hi not in keep_idx and t.dep_ not in KEEP_INDEP:
                    keep_idx.discard(i)
                    changed = True
        return keep_idx

    def do_compress(ratio):
        k = max(1, int(round(len(rows) * ratio)))
        k = max(k, sum(1 for r in rows if r["must"]))       # 至少装下必保词
        order = sorted(rows, key=lambda r: (not r["must"], -r["score"]))
        keep_idx = close_deps({r["idx"] for r in order[:k]})
        kept = [r for r in rows if r["idx"] in keep_idx]
        kept.sort(key=lambda r: r["idx"])
        return {"text": " ".join(r["w"] for r in kept),
                "n": len(kept), "total": len(rows),
                "ratio": round(len(kept) / max(len(rows), 1), 3)}

    rows_sorted = sorted(rows, key=lambda r: -r["score"])
    n_keep = max(1, int(round(len(rows) * 0.2)))
    for i, r in enumerate(rows_sorted):
        r["keep"] = i < n_keep

    return {
        "sentence": text,
        "skeleton": sk["skeleton"],
        "nodes": sk["nodes"],
        "edges": sk["edges"],
        "tokens": rows_sorted,
        "keep_n": n_keep,
        "total_n": len(rows),
        "compressed": {"50": do_compress(0.5), "30": do_compress(0.3),
                       "20": do_compress(0.2), "10": do_compress(0.1)},
        "must_words": sorted(must),
        "prompt": to_prompt(sk),
        "meta": {"model": "角色先验 × 词频 × 代词降权（规则版）",
                 "samples": 0},
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            try:
                with open(HTML, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            except FileNotFoundError:
                self._send(404, "view10.html 不存在")
        elif self.path == "/api/health":
            self._send(200, json.dumps({"ok": True}))
        else:
            self._send(404, "not found")

    def do_POST(self):
        if self.path != "/api/analyze":
            self._send(404, "not found")
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
            res = analyze_text(data.get("text", ""))
            self._send(200, json.dumps(res, ensure_ascii=False))
        except Exception as e:
            self._send(500, json.dumps({"error": str(e)}, ensure_ascii=False))


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8770
    print("http://127.0.0.1:%d" % port, flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
