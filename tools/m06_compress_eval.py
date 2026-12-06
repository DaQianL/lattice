# -*- coding: utf-8 -*-
"""
复现实验 06：信息压缩机（成品）效果评测。

A. 段落压缩评测（Word Importance Dataset，50 段真人排序标注）
   对每段调用成品接口 serve_ui.analyze_text，取 50% / 30% / 20% / 10% 四档压缩结果，
   与真人标注对比：
     · 召回 = 保留词中「真人重要词」占比
     · 精确 = 保留词中「真人重要词」占保留词的比例
   两种「重要词」定义：
     (a) 被标注过的词（y > 0）
     (b) 每段按真人排序取前 20% 的词
   基线：
     · 随机保留同比例词（解析期望）
     · 去功能词基线：保留全部非功能词（不删实词）

B. sample_text.txt 实际压缩：原文 / 压缩文 / 词数 / 实际压缩率

C. 必保词（骨架成分）保留率：压缩后是否仍含骨架中心词与连接词

输出：metrics/m06_compress.json, figures/fig10_compress_curve.png,
      metrics/sample_text_compressed.txt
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
import os, sys, json, csv, random, re
import numpy as np

BASE = ROOT
OUT = ROOT
sys.path.insert(0, BASE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False

from serve_ui import analyze_text
from analyze_sentence_mlp import FUNC_WORDS

D = os.path.join(BASE, "data", "wordimp")
TASK = os.path.join(D, "96fb9286-9cbb-421d-9f68-82dc4d30b5ff.csv")
RANK = os.path.join(D, "25ebe4b1-56b2-4792-a3fc-ef291e1784d3.csv")
ASSIGN = os.path.join(D, "5d190ecc-1f05-4440-8d74-f67948e4871c.csv")
RATIOS = ["50", "30", "20", "10"]


def load_wordimp():
    tasks = {r["id"]: r["content"] for r in csv.DictReader(open(TASK, encoding="utf-8"))}
    a2t = {r["id"]: r["task_id"] for r in csv.DictReader(open(ASSIGN, encoding="utf-8"))}
    agg = {}
    for r in csv.DictReader(open(RANK, encoding="utf-8")):
        tid = a2t.get(r["assignment_id"])
        if tid is None:
            continue
        try:
            wo = json.loads(r["word_order"])
        except Exception:
            continue
        for k, item in enumerate(wo):
            agg.setdefault((tid, item["position"]), []).append(k + 1)
    return tasks, agg


def align(toks, seq):
    """wordimp 的 token 列表（含标点与 's）与 spaCy 的 alpha token 序列对齐。
    返回 seq 每个位置对应的原始 token 下标；无法对齐返回 None。"""
    cand = [(i, t) for i, t in enumerate(toks) if re.fullmatch(r"[A-Za-z]+", t)]
    if len(cand) != len(seq):
        return None
    for (i, t), s in zip(cand, seq):
        if t.lower() != s.lower():
            return None
    return [i for i, _ in cand]


def eval_segments():
    tasks, agg = load_wordimp()
    per_ratio = {r: {"rec_a": [], "prec_a": [], "rec_b": [], "prec_b": [],
                     "kept": [], "total": []} for r in RATIOS}
    base_func = {"rec_a": [], "prec_a": [], "rec_b": [], "prec_b": [], "kept": [], "total": []}
    rand_rec_b = {r: [] for r in RATIOS}
    must_kept, must_total = 0, 0
    skipped = 0
    samples = []

    for tid, content in tasks.items():
        toks = content.split()
        y = np.zeros(len(toks))
        for i in range(len(toks)):
            lst = agg.get((tid, i))
            if lst:
                y[i] = 1.0 / np.mean(lst)
        res = analyze_text(content)
        if "error" in res:
            skipped += 1
            continue
        rows = res["tokens"]
        n = len(rows)
        # rows 已按 score 降序；用 idx 回原顺序
        seq = [None] * n
        for r in rows:
            seq[r["idx"]] = r["w"].lower()
        orig = align(toks, seq)
        if orig is None:
            skipped += 1
            continue
        yo = np.array([y[i] for i in orig])          # 对齐到 seq 位置的重要性
        idx_of = {r["idx"]: i for i, r in enumerate(rows)}

        imp_a = {j for j in range(n) if yo[j] > 0}
        k20 = max(1, int(round(n * 0.2)))
        imp_b = set(np.argsort(-yo)[:k20].tolist())

        for key in RATIOS:
            comp = res["compressed"][key]
            kept_words = set(comp["text"].lower().split())
            kept_idx = {j for j in range(n) if seq[j] in kept_words}
            for tag, imp in (("a", imp_a), ("b", imp_b)):
                hit = len(kept_idx & imp)
                per_ratio[key]["rec_" + tag].append(hit / max(len(imp), 1))
                per_ratio[key]["prec_" + tag].append(hit / max(len(kept_idx), 1))
            per_ratio[key]["kept"].append(len(kept_idx))
            per_ratio[key]["total"].append(n)
            rand_rec_b[key].append(len(imp_b) / max(n, 1))

        # 去功能词基线
        keep_f = {j for j in range(n) if seq[j] not in FUNC_WORDS}
        for tag, imp in (("a", imp_a), ("b", imp_b)):
            hit = len(keep_f & imp)
            base_func["rec_" + tag].append(hit / max(len(imp), 1))
            base_func["prec_" + tag].append(hit / max(len(keep_f), 1))
        base_func["kept"].append(len(keep_f)); base_func["total"].append(n)

        # 必保词保留率
        must = set(res.get("must_words", []))
        comp20 = set(res["compressed"]["20"]["text"].lower().split())
        for mw in must:
            must_total += 1
            if mw in comp20:
                must_kept += 1

        if len(samples) < 5:
            samples.append({"tid": tid, "n": n,
                            "compressed_20": res["compressed"]["20"]["text"],
                            "skeleton": res["skeleton"],
                            "must": sorted(must)})

    def mean(v):
        return round(float(np.mean(v)), 4) if v else None

    out = {"n_segments_used": len(per_ratio["20"]["total"]), "n_skipped": skipped,
           "ratios": {}, "baseline_no_funcwords": {}, "samples": samples,
           "must_word_keep_rate_at_20pct": round(must_kept / max(must_total, 1), 4),
           "must_words_total": must_total}
    for key in RATIOS:
        d = per_ratio[key]
        out["ratios"][key] = {
            "actual_ratio": round(sum(d["kept"]) / max(sum(d["total"]), 1), 4),
            "recall_labeled": mean(d["rec_a"]), "precision_labeled": mean(d["prec_a"]),
            "recall_top20": mean(d["rec_b"]), "precision_top20": mean(d["prec_b"]),
            "random_recall_top20": mean(rand_rec_b[key]),
        }
    for k in ("rec_a", "prec_a", "rec_b", "prec_b"):
        base_func[k] = mean(base_func[k])
    base_func["actual_ratio"] = round(sum(base_func["kept"]) / max(sum(base_func["total"]), 1), 4)
    out["baseline_no_funcwords"] = base_func
    return out


def eval_sample_text():
    path = os.path.join(BASE, "data", "sample_text.txt")
    text = open(path, encoding="utf-8").read().strip()
    import re
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)) if s.strip()]
    rows, tot_in, tot_out = [], 0, 0
    for s in sents:
        r = analyze_text(s)
        if "error" in r:
            rows.append({"sent": s, "error": r["error"]}); continue
        c = r["compressed"]["20"]["text"]
        end = s.rstrip()[-1] if s.rstrip()[-1] in ".!?" else "."
        tot_in += len(s.split()); tot_out += len(c.split())
        rows.append({"sent": s, "skeleton": r["skeleton"], "compressed_20": c + end,
                     "n_in": len(s.split()), "n_out": len(c.split())})
    joined = " ".join(x.get("compressed_20", x["sent"]) for x in rows)
    open(os.path.join(OUT, "metrics", "sample_text_compressed.txt"), "w",
         encoding="utf-8").write(joined)
    return {"n_sentences": len(sents), "words_in": tot_in, "words_out": tot_out,
            "actual_ratio": round(tot_out / max(tot_in, 1), 4), "per_sentence": rows,
            "compressed_text": joined}


def main():
    res = {"A_segment_eval": eval_segments(), "B_sample_text": eval_sample_text()}
    json.dump(res, open(os.path.join(OUT, "metrics", "m06_compress.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=2)

    A = res["A_segment_eval"]
    xs = [int(k) / 100 for k in RATIOS]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.0))
    axes[0].plot(xs, [A["ratios"][k]["recall_top20"] for k in RATIOS], "o-",
                 color="#4C72B0", label="Lattice 压缩机")
    axes[0].plot(xs, [A["ratios"][k]["random_recall_top20"] for k in RATIOS], "s--",
                 color="#C44E52", label="随机保留（期望）")
    axes[0].set_xlabel("目标保留比例"); axes[0].set_ylabel("真人 top-20% 重要词召回")
    axes[0].set_title("召回 vs 压缩率"); axes[0].legend(fontsize=8)

    axes[1].plot(xs, [A["ratios"][k]["precision_top20"] for k in RATIOS], "o-",
                 color="#55A868", label="Lattice 压缩机")
    axes[1].axhline(0.2, color="#C44E52", ls="--", label="随机基线 0.20")
    bf = A["baseline_no_funcwords"]
    if bf.get("prec_b") is not None:
        axes[1].axhline(bf["prec_b"], color="#8172B2", ls=":",
                        label="去功能词基线 %.3f" % bf["prec_b"])
    axes[1].set_xlabel("目标保留比例"); axes[1].set_ylabel("精确（保留词中重要词占比）")
    axes[1].set_title("精确 vs 压缩率"); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figures", "fig10_compress_curve.png"), dpi=150)
    plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k != "B_sample_text"},
                     ensure_ascii=False, indent=2))
    print("\n【sample_text 压缩】", res["B_sample_text"]["words_in"], "→",
          res["B_sample_text"]["words_out"], "词，比例",
          res["B_sample_text"]["actual_ratio"])


if __name__ == "__main__":
    main()
