# -*- coding: utf-8 -*-
"""单独构建词形表：扫全部语料，收集 lemma -> 各形态的写法（不动 37 维统计）"""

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
import os, sys, time, json
import spacy
from forms import FormTable, slot_of

CORPUS_DIRS = [LPATH("data", "corpus"), LPATH("data", "corpus2"),
               LPATH("data", "corpus3"), LPATH("data", "corpus4"),
               LPATH("data", "corpus5")]
OUT = LPATH("data", "word_forms.json")
MAX_CHARS_PER_FILE = int(sys.argv[1]) if len(sys.argv) > 1 else 3000000
CHUNK = 400000

nlp = spacy.load("en_core_web_md")

texts = []
for d in CORPUS_DIRS:
    if not os.path.isdir(d):
        continue
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".txt"):
            continue
        fp = os.path.join(d, fn)
        txt = open(fp, encoding="utf-8").read()
        if len(txt) < 500:
            continue
        texts.append(txt[:MAX_CHARS_PER_FILE])

chunks = []
for txt in texts:
    for i in range(0, len(txt), CHUNK):
        chunks.append(txt[i:i + CHUNK])
print("文件 %d → 分块 %d → %.1f 百万字符" % (len(texts), len(chunks), sum(len(c) for c in chunks)/1e6), flush=True)

tbl = FormTable()
t0 = time.time()
n_tok = 0
for di, doc in enumerate(nlp.pipe(chunks, batch_size=2), 1):
    for t in doc:
        if not t.is_alpha:
            continue
        n_tok += 1
        tbl.add(t.lemma_.lower(), slot_of(t), t.text)
    if di % 10 == 0:
        print("  %d/%d 块 | %d 词元 | %d token | %.0fs" % (
            di, len(chunks), len(tbl.data), n_tok, time.time() - t0), flush=True)

cmp, alts = tbl.dump(OUT, min_count=1)
print("=== 词形表：%d 个词元，%d 条词形，%d 条多写法，%.1f MB ===" % (
    len(cmp), sum(len(v) for v in cmp.values()), sum(len(v) for v in alts.values()),
    os.path.getsize(OUT)/1048576))

# 抽查关键动词
print("\n抽查：")
for lem in ["go", "be", "say", "have", "do", "make", "take", "child", "good", "run"]:
    print("  %-8s %s" % (lem, cmp.get(lem, "未收录")))
    if lem in alts:
        print("  %-8s 多写法: %s" % ("", alts[lem]))
