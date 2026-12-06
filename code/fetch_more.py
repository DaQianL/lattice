# -*- coding: utf-8 -*-
"""多文体英文语料扩容：自动探测文本列，尽量覆盖各种语体"""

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
import os, traceback
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from datasets import load_dataset

OUT = LPATH("data", "corpus2")
os.makedirs(OUT, exist_ok=True)

# (文件名, repo, 配置, 截断条数, 说明)
JOBS = [
    ("1_wiki_big",   "Salesforce/wikitext",              "wikitext-2-raw-v1", 200000, "维基百科"),
    ("2_news_big",   "fancyzhx/ag_news",                 None,                 9000, "新闻"),
    ("3_dialog_big", "li2017dailydialog/daily_dialog",   None,                 4000, "日常对话"),
    ("4_jokes_big",  "SocialGrep/one-million-reddit-jokes", None,             40000, "Reddit段子"),
    ("5_tweet",      "tweet_eval",                       "sentiment",          6000, "推文"),
    ("6_review",     "fancyzhx/amazon_polarity",         None,                 8000, "商品评论"),
    ("7_sciq",       "allenai/sciq",                     None,                 4000, "科学问答"),
    ("8_poem",       "google-research-datasets/poem_sentiment", None,          2000, "诗歌"),
]

TEXT_KEYS = ("text", "sentence", "content", "document", "question",
             "support", "body", "title", "dialog", "utterances", "joke", "selftext")

def pick_cols(ds):
    return ds.column_names

def extract(ds, limit):
    cols = ds.column_names
    keys = [k for k in TEXT_KEYS if k in cols]
    if not keys:
        keys = [c for c in cols if ds.features[c].dtype == "string"][:3]
    parts = []
    for r in ds:
        vals = []
        for k in keys:
            v = r.get(k)
            if isinstance(v, list):
                vals.extend(str(x) for x in v)
            elif v:
                vals.append(str(v).replace("__eou__", " ").strip())
        s = " ".join(x for x in vals if x)
        if s: parts.append(s)
        if len(parts) >= limit: break
    return parts

done = []
for name, repo, cfg, limit, desc in JOBS:
    path = os.path.join(OUT, name + ".txt")
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        print(f"[skip] {name} 已存在 {os.path.getsize(path)//1024}KB", flush=True)
        done.append(name); continue
    try:
        if cfg:
            ds = load_dataset(repo, cfg, split="train", streaming=True)
        else:
            ds = load_dataset(repo, split="train", streaming=True)
        parts = extract(ds, limit)
        txt = "\n".join(parts) if name.startswith(("3_", "5_", "8_")) else "\n\n".join(parts)
        open(path, "w", encoding="utf-8").write(txt)
        print(f"[ok] {name} ({desc}): {len(parts)} 条 {len(txt)} 字符", flush=True)
        done.append(name)
    except Exception as e:
        print(f"[fail] {name} ({desc}): {str(e)[:120]}", flush=True)

print("=== 抓取完成，成功", len(done), "/", len(JOBS), "===")
for fn in sorted(os.listdir(OUT)):
    print("  ", fn, os.path.getsize(os.path.join(OUT, fn)) // 1024, "KB")
