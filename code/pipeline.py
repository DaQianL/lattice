# -*- coding: utf-8 -*-
"""统计流水线：读语料 → spaCy 标注 → 37 维统计 → 每批写 data.json（面板实时刷新）"""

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
import os, json, time, random
import spacy
from forms import FormTable, slot_of

CORPUS_DIRS = [LPATH("data", "corpus"), LPATH("data", "corpus2"), LPATH("data", "corpus3"), LPATH("data", "corpus4"), LPATH("data", "corpus5")]
OUT_JSON = LPATH("experiments", "data.json")
OUT_VEC = LPATH("data", "word_vectors.npy")
OUT_VEC_META = LPATH("data", "word_vectors_meta.json")
OUT_VEC_SAMPLE = LPATH("data", "word_vectors_sample.json")
OUT_LOOKUP = LPATH("experiments", "word_lookup.json")
OUT_FORMS = LPATH("data", "word_forms.json")
MIN_FREQ = 3         # 导出词向量的最低词频
BATCH = 400          # 每批句数

ROLE_NAMES = ["施事", "受事", "当事", "致事", "主事", "与事", "客事·分事", "数量·程度",
              "工具", "材料", "方式", "时间", "处所", "方向·源点·终点", "范围", "原因", "目的",
              "谓词"]
POS_NAMES = ["指称位", "陈述位", "描摹位", "状貌位", "关系位", "数量位", "指代位", "助语位"]
MORPH_NAMES = ["基本形", "群体/复数", "已然/完成", "持续/进行", "经历", "三单一致",
               "比较级", "最高级", "被动/处置", "名物化/连接", "疑问/否定"]

REP_WORDS = [("he", "施事"), ("yesterday", "时间"), ("say", "谓词"), ("money", "受事")]

# ---------- 映射规则 ----------
def pos_idx(t):
    p = t.pos_
    if p in ("NOUN", "PROPN"): return 0
    if p == "VERB": return 1
    if p == "ADJ": return 2
    if p == "ADV": return 3
    if p in ("ADP", "CCONJ", "SCONJ"): return 4
    if p in ("NUM", "DET"): return 5
    if p == "PRON": return 6
    return 7  # PART/AUX/INTJ/X

def morph_idx(t):
    """token → 11 形态位。
    0基本形 1复数 2已然 3进行 4经历 5三单 6比较 7最高 8被动 9名物化连接 10疑问否定"""
    m = t.morph
    deg = m.get("Degree") or []; num = m.get("Number") or []
    tense = m.get("Tense") or []; vf = m.get("VerbForm") or []
    low = t.lower_
    # --- 名物化/连接（9）：从句标记、并列连词、所有格、动名词、动词派生名词 ---
    if t.dep_ in ("mark", "cc"): return 9              # that/whether/if 引导从句；and/but/or 连接
    if t.dep_ == "case" and low in ("'s", "\u2019s"): return 9   # 所有格 's
    if t.tag_ == "VBG" and t.dep_ in ("nsubj", "dobj", "pobj", "attr", "nsubjpass", "dative"):
        return 9                                       # 动名词当名词用 → 名物化
    if t.pos_ == "NOUN" and low.endswith(("tion", "sion", "ment", "ness", "ity", "ance", "ence", "ism")):
        return 9                                       # 动词派生名词 → 名物化
    if "Cmp" in deg: return 6
    if "Sup" in deg: return 7
    if t.dep_ == "auxpass": return 8                  # 被动
    if t.dep_ == "neg" or t.lemma_.lower() == "not": return 10
    if "Part" in vf:
        if "Past" in tense: return 4                  # 过去分词 → 经历
        return 3                                      # 现在分词 → 进行
    if "Past" in tense: return 2                      # 过去式 → 已然
    if "Fin" in vf and "Pres" in tense:
        if t.pos_ == "VERB" and t.text.endswith("s") and not t.text.endswith("ss"):
            return 5                                  # 三单
        return 0
    if "Plur" in num: return 1
    if t.tag_ in ("VBG",): return 3
    if t.tag_ in ("VBN",): return 4
    return 0

def role_idx(t):
    """token → 18 角色位。
    0施事 1受事 2当事 3致事 4主事 5与事 6客事 7数量·程度
    8工具 9材料 10方式 11时间 12处所 13方向 14范围 15原因 16目的 17谓词"""
    dep = t.dep_
    h = t.head.lemma_.lower() if (t.head is not None and t.head is not t) else ""
    if t.pos_ == "VERB" and dep in ("ROOT", "conj"): return 17
    if dep == "nsubj":
        if h in ("be", "seem", "become", "feel", "look", "appear", "remain", "sound"):
            return 2                                  # 系动词主语 → 当事
        if h in ("make", "cause", "let", "force", "have", "get", "keep"):
            return 3                                  # 使役动词主语 → 致事
        return 0                                      # 施事
    if dep == "nsubjpass": return 1
    if dep in ("dobj", "obj"): return 1
    if dep in ("ccomp", "csubj", "csubjpass"): return 6   # 从句宾语/主语 → 客事（说的/想的内容）
    if dep in ("iobj", "dative"): return 5
    if dep in ("obl:tmod", "nmod:tmod", "npadvmod"): return 11
    if dep == "pobj":
        # 部分/整体结构：one of / some of / most of / half of → 分事
        hh = t.head.head if (t.head is not None and t.head.head is not None) else None
        if t.head.lemma_.lower() == "of" and hh is not None:
            if hh.pos_ in ("NUM",) or hh.lemma_.lower() in (
                    "one", "some", "many", "most", "all", "none", "each", "either",
                    "neither", "half", "part", "rest", "number", "lot", "couple",
                    "dozen", "third", "quarter", "plenty", "few", "several", "both"):
                return 6                              # 分事
        if h in ("in", "on", "at", "near", "under", "behind", "inside", "outside", "above", "below"):
            return 12                                 # 处所
        if h in ("to", "toward", "towards", "into", "onto", "from", "off"):
            return 13                                 # 方向·源点·终点
        if h in ("with", "by", "using", "via", "through"):
            return 8                                  # 工具
        if h in ("of", "made"):
            return 9                                  # 材料
        if h in ("for",):
            return 16                                 # 目的
        if h in ("because", "due", "owing", "since"):
            return 15                                 # 原因
        return 14                                     # 其余 → 范围
    if dep == "advcl" and h in ("because", "since", "as"): return 15
    if dep == "acomp" or dep == "oprd": return 4
    if dep == "attr": return 4
    if dep == "amod": return 10
    if dep == "advmod":
        if t.text.lower() in ("yesterday", "today", "tomorrow", "now", "then",
                              "soon", "later", "recently", "already", "still"):
            return 11
        return 10                                     # 方式
    if dep == "det": return 7
    if dep == "compound": return 9                    # 名物化/连接
    if dep == "nmod": return 14
    return None

# ---------- 读语料 ----------
print("加载 spaCy en_core_web_md ...")
nlp = spacy.load("en_core_web_md")
texts = []
for d in CORPUS_DIRS:
    if not os.path.isdir(d): continue
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".txt"): continue
        fp = os.path.join(d, fn)
        txt = open(fp, encoding="utf-8").read()
        if len(txt) < 500: continue
        texts.append((fn, txt))
        print("  语料:", fn, len(txt), "字符")

print("spaCy 标注中（流式：边标注边统计，不保留句子对象）...")
MAX_CHARS_PER_FILE = 3000000
CHUNK = 400000
chunks = []
for fn, text in texts:
    text = text[:MAX_CHARS_PER_FILE]
    for k in range(0, len(text), CHUNK):
        chunks.append(text[k:k+CHUNK])
print(f"  {len(texts)} 个文件 → {len(chunks)} 个分块 → {sum(len(c) for c in chunks)//1000} 千字符")

# ---------- 统计状态 ----------
c_role = [0]*18; c_pos = [0]*8; c_morph = [0]*11
n_tok = 0; n_mapped = 0; n_sents = 0
word_counts = {}; word_seen = {}
word_pos = {}; word_morph = {}
form_tbl = FormTable()
seen_lemmas = set()
hist_dim = []; hist_word = {}; hist_batches = []; hist_newrate = []; hist_maxdelta = []

b_sent = 0; b_tok = 0; b_new = 0
prev_dim = [0.0]*37
n_batches = 0

MAXPTS = 300

def _ds(arr, k=MAXPTS):
    n = len(arr)
    if n <= k: return list(arr)
    step = n / float(k)
    return [arr[min(n - 1, int(i * step))] for i in range(k)]

def cur_dim():
    return ([c_role[i]/max(1, n_mapped) for i in range(18)]
            + [c_pos[i]/max(1, n_tok) for i in range(8)]
            + [c_morph[i]/max(1, n_tok) for i in range(11)])

def write_json():
    dim_est = cur_dim()
    dims = ([{"group": "角色位", "name": ROLE_NAMES[i], "stable": dim_est[i],
              "points": _ds(h)} for i, h in enumerate(hist_dim[:18])]
            + [{"group": "词类位", "name": POS_NAMES[i],
                "stable": dim_est[18+i], "points": _ds(h)}
               for i, h in enumerate(hist_dim[18:26])]
            + [{"group": "形态位", "name": MORPH_NAMES[i],
                "stable": dim_est[26+i], "points": _ds(h)}
               for i, h in enumerate(hist_dim[26:])])
    series = []
    for w, rn in REP_WORDS:
        cnt = word_counts.get(w, [0]*18)
        seen = max(1, word_seen.get(w, 0))
        ri = ROLE_NAMES.index(rn)
        est = cnt[ri] / seen
        pts = _ds(hist_word.get((w, ri), []))
        series.append({"label": f"{w} → {rn}", "color": "#4F6BED",
                       "stable": est, "points": pts})
    data = {
        "residual": {"iterations": list(range(1, len(_ds(hist_batches))+1)),
                     "train": _ds(hist_newrate), "val": _ds(hist_maxdelta)},
        "convergence": {"corpusSizes": _ds(hist_batches), "series": series},
        "dims": dims,
    }
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    for _ in range(50):
        try:
            os.replace(tmp, OUT_JSON)
            break
        except PermissionError:
            time.sleep(0.05)

def close_batch():
    global b_sent, b_tok, b_new, prev_dim, n_batches
    if b_sent == 0: return
    cur = cur_dim()
    for i in range(37):
        if len(hist_dim) <= i: hist_dim.append([])
        hist_dim[i].append(cur[i])
    for w, rn in REP_WORDS:
        ri = ROLE_NAMES.index(rn)
        cnt = word_counts.get(w, [0]*18); seen = max(1, word_seen.get(w, 0))
        hist_word.setdefault((w, ri), []).append(cnt[ri]/seen)
    hist_batches.append(n_sents)
    hist_newrate.append(round(b_new/max(1, b_tok), 4))
    hist_maxdelta.append(round(max(abs(cur[i]-prev_dim[i]) for i in range(37)), 5))
    write_json()
    n_batches += 1
    prev_dim = cur
    b_sent = 0; b_tok = 0; b_new = 0

t0 = time.time()
doc_i = 0
for doc in nlp.pipe(chunks, batch_size=2):
    doc_i += 1
    for sent in doc.sents:
        b_sent += 1; n_sents += 1
        for t in sent:
            if not t.is_alpha or t.is_space: continue
            n_tok += 1; b_tok += 1
            lem = t.lemma_.lower()
            if lem not in seen_lemmas:
                seen_lemmas.add(lem); b_new += 1
                word_counts[lem] = [0]*18; word_seen[lem] = 0
                word_pos[lem] = [0]*8; word_morph[lem] = [0]*11
            word_seen[lem] += 1
            form_tbl.add(lem, slot_of(t), t.text)
            pi = pos_idx(t); mi = morph_idx(t)
            c_pos[pi] += 1; c_morph[mi] += 1
            word_pos[lem][pi] += 1; word_morph[lem][mi] += 1
            ri = role_idx(t)
            if ri is not None:
                n_mapped += 1
                c_role[ri] += 1
                word_counts[lem][ri] += 1
        if b_sent >= BATCH:
            close_batch()
            if n_batches % 20 == 0:
                print(f"批 {n_batches} | 句 {n_sents} | 词 {n_tok} | 新词率 {hist_newrate[-1]:.3f} "
                      f"| 最大维变化 {hist_maxdelta[-1]:.4f} | {time.time()-t0:.0f}s", flush=True)
    if doc_i % 20 == 0:
        print(f"  进度 {doc_i}/{len(chunks)} 块 | 句 {n_sents} | 词 {n_tok} | {time.time()-t0:.0f}s", flush=True)

close_batch()
print(f"=== 完成：{n_batches} 批 {n_sents} 句 / {n_tok} 词，data.json 已写（总耗时 {time.time()-t0:.0f}s）===")

# ---------- 导出词向量库：每个词一条 37 维 ----------
import numpy as np

rows, words, freqs = [], [], []
for w, seen in word_seen.items():
    if seen < MIN_FREQ:
        continue
    rc = word_counts.get(w, [0]*18)
    pc = word_pos.get(w, [0]*8)
    mc = word_morph.get(w, [0]*11)
    rs = sum(rc)
    role_vec = [(c / rs) if rs else 0.0 for c in rc]      # 该词的角色分布（和为 1）
    pos_vec = [c / seen for c in pc]                       # 该词的词类分布
    morph_vec = [c / seen for c in mc]                     # 该词的形态分布
    rows.append(role_vec + pos_vec + morph_vec)
    words.append(w); freqs.append(seen)

arr = np.asarray(rows, dtype=np.float32)
# 整行 L1 归一化：每个词的 37 维和 = 1（三组各占 1/3 → 合成一张完整概率分布）
rs = arr.sum(axis=1, keepdims=True)
arr = arr / np.maximum(rs, 1e-8)
np.save(OUT_VEC, arr)
meta = {
    "count": int(arr.shape[0]),
    "dim": int(arr.shape[1]),
    "dims": ROLE_NAMES + POS_NAMES + MORPH_NAMES,
    "words": words,
    "freqs": freqs,
    "min_freq": MIN_FREQ,
    "total_tokens": int(n_tok),
    "rule": "每行 L1 归一化：37 维之和 = 1（角色组 / 词类组 / 形态组各约 1/3）",
    "normalize": "L1_row",
}
json.dump(meta, open(OUT_VEC_META, "w", encoding="utf-8"), ensure_ascii=False)

# 高频 300 词的样本（方便直接看）
order = sorted(range(len(words)), key=lambda i: -freqs[i])[:300]
sample = {words[i]: {"freq": freqs[i], "vec": [round(float(x), 5) for x in arr[i]]}
          for i in order}
json.dump(sample, open(OUT_VEC_SAMPLE, "w", encoding="utf-8"), ensure_ascii=False)

# 面板查询用：词 → 37 维紧凑表
lookup = {words[i]: [round(float(x), 5) for x in arr[i]] for i in range(len(words))}
json.dump({"dim": int(arr.shape[1]), "normalize": "L1_row",
           "dims": ROLE_NAMES + POS_NAMES + MORPH_NAMES,
           "groups": [["角色位", 0, 18], ["词类位", 18, 26], ["形态位", 26, 37]],
           "vectors": lookup}, open(OUT_LOOKUP, "w", encoding="utf-8"), ensure_ascii=False)
print("    查询表:", OUT_LOOKUP, os.path.getsize(OUT_LOOKUP) // 1024, "KB")

fcmp = form_tbl.dump(OUT_FORMS)
print(f"=== 词形表：{len(fcmp)} 词元 / {sum(len(v) for v in fcmp.values())} 条词形 ===")
print("    ", OUT_FORMS)

print(f"=== 词向量库导出：{arr.shape[0]} 词 × {arr.shape[1]} 维（词频 >= {MIN_FREQ}）===")
print("   ", OUT_VEC)
print("   ", OUT_VEC_META)
