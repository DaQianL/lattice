# -*- coding: utf-8 -*-
"""多源英文语料抓取：全部经 hf-mirror，覆盖 官方书面语→新闻→口语→民间段子"""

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
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from datasets import load_dataset

OUT = LPATH("data", "corpus")
os.makedirs(OUT, exist_ok=True)


def save(name, text):
    p = os.path.join(OUT, name + ".txt")
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[ok] {name}: {len(text)} 字符 -> {p}")


# ---- 1. 官方书面语：wikitext-2（维基百科风格）----
try:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    buf = "".join(ds["text"][:80000])
    save("1_wiki", buf[:500000])
except Exception as e:
    print("[skip] wikitext:", e)

# ---- 2. 新闻：ag_news ----
try:
    ds = load_dataset("fancyzhx/ag_news", split="train[:4000]")
    save("2_news", "\n\n".join(r["text"] for r in ds))
except Exception as e:
    print("[skip] ag_news:", e)

# ---- 3. 日常口语：daily_dialog ----
try:
    ds = load_dataset("li2017dailydialog/daily_dialog", split="train[:2000]")
    lines = []
    for r in ds:
        lines.append(r["dialog"].replace("__eou__", "").strip())
    save("3_dialog", "\n\n".join(lines))
except Exception as e:
    print("[skip] daily_dialog:", e)

# ---- 4. 民间段子：reddit jokes（含荤段子）----
try:
    ds = load_dataset("SocialGrep/one-million-reddit-jokes", split="train[:15000]")
    cols = ds.column_names
    parts = []
    for r in ds:
        t = " ".join(str(r.get(c, "")) for c in ("title", "body", "selftext", "joke")
                     if c in cols and r.get(c))
        if t.strip():
            parts.append(t)
    save("4_reddit_jokes", "\n\n".join(parts))
except Exception as e:
    print("[skip] reddit_jokes:", e)

print("=== 语料抓取完成 ===")
for fn in sorted(os.listdir(OUT)):
    print("  ", fn, os.path.getsize(os.path.join(OUT, fn)), "bytes")
