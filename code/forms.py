# -*- coding: utf-8 -*-
"""词形表：把 lemma 还原成具体词形（go -> went / goes / gone）。
37 维只管“该用什么形态”，这张表管“那个形态怎么写”。"""
import json

SLOTS = ["base", "pres", "3sg", "past", "past_part", "ing", "plur", "cmp", "sup"]


def slot_of(t):
    """token -> 形态槽位名。返回 None 表示不参与词形表。"""
    m = t.morph
    vf = m.get("VerbForm") or []
    tense = m.get("Tense") or []
    num = m.get("Number") or []
    deg = m.get("Degree") or []

    if "Cmp" in deg: return "cmp"
    if "Sup" in deg: return "sup"

    if "Inf" in vf: return "base"
    if "Part" in vf:
        return "past_part" if "Past" in tense else "ing"
    if "Fin" in vf:
        if "Past" in tense: return "past"
        if "Pres" in tense:
            if t.tag_ == "VBZ": return "3sg"
            return "pres"

    # 名词/形容词/副词：只有原形和屈折之分
    if t.pos_ in ("NOUN", "PROPN"):
        return "plur" if "Plur" in num else "base"
    if t.pos_ in ("ADJ", "ADV", "PRON", "DET"):
        return "base"
    # 动词原形（无形态标注时）
    if t.pos_ == "VERB":
        return "base"
    return None


class FormTable:
    """收集 lemma -> {slot: {form: count}}，最终取每槽最高频形式。"""

    def __init__(self):
        self.data = {}

    def add(self, lemma, slot, text):
        if slot is None:
            return
        w = text.lower()
        if not w.isalpha():
            return
        d = self.data.setdefault(lemma, {})
        s = d.setdefault(slot, {})
        s[w] = s.get(w, 0) + 1

    def compact(self, min_count=1):
        """输出 {lemma: {slot: form}}，只保留出现过的槽位。
        同一槽有多个写法时（was/were、said/says），全部记进 alts。"""
        out, alts = {}, {}
        for lemma, slots in self.data.items():
            row, arow = {}, {}
            for slot, cnts in slots.items():
                total = sum(cnts.values())
                form, c = max(cnts.items(), key=lambda kv: kv[1])
                if c < min_count:
                    continue
                row[slot] = form
                # 次高频写法：至少 5% 份额且有 3 次以上
                others = [f for f, n in sorted(cnts.items(), key=lambda kv: -kv[1])
                          if f != form and n >= 3 and n / total >= 0.05]
                if others:
                    arow[slot] = [form] + others
            if row:
                out[lemma] = row
            if arow:
                alts[lemma] = arow
        return out, alts

    def dump(self, path, min_count=1):
        cmp, alts = self.compact(min_count)
        obj = {"_doc": "lemma -> 形态槽位 -> 词形（取自语料最高频写法）；同一槽多写法见 alts",
               "slots": SLOTS, "lemmas": len(cmp),
               "forms": cmp, "alts": alts}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        return cmp, alts
