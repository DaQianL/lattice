# NOTICE · 第三方资源与许可

本仓库的**源代码**采用 MIT（[`LICENSE`](LICENSE)），**文档**采用 CC BY 4.0（[`LICENSE-DOCS.md`](LICENSE-DOCS.md)）。
但 `data/` 下的数据是第三方资源的直接副本或派生作品，**不受上述两个许可覆盖**，各自沿用上游许可。

---

## 1. ConceptNet 5.5 + ATOMIC（→ CC BY-SA 4.0）

| 项 | 内容 |
|---|---|
| 用途 | 构建「因果 / 目的 / 承接」三类词对关系，以及语义段向量 |
| 涉及文件 | `data/kg_pairs.json`（90,656 条词对）、`data/kg_sem_vec.npy`（46 MB，语义段向量）、`data/relfn_*_sem*.npz`、`data/word_svd_kg.npz` |
| 上游 | ConceptNet 5.5 — Speer, Chin & Havasi, AAAI 2017；ATOMIC — Sap et al., AAAI 2019 |
| 上游许可 | ConceptNet：**CC BY-SA 4.0**；ATOMIC：**CC BY 4.0** |
| 本包处理 | 视为**派生数据**，整体按 **CC BY-SA 4.0** 发布。你若再分发这些 `.npy` / `.json`，需保留同样的 CC BY-SA 4.0 并署名上游 |

> 这意味着：**想商用 `kg_sem_vec.npy` 等派生文件，必须遵守 CC BY-SA（含相同方式共享）**，与 MIT 的宽松条款不兼容。若你只需要代码，删除 `data/kg_*` 与 `data/*_sem*` 即可纯 MIT 使用。

## 2. Word Importance Dataset（→ CC BY 4.0）

| 项 | 内容 |
|---|---|
| 用途 | 真人标注的词重要性评测集（本项目唯一非 AI 自标的金标准） |
| 涉及文件 | `data/wordimp/*.csv`、`*.json` |
| 上游 | Osuský, Adam & Javorský, Dávid (2024). *Word Importance Dataset*. LINDAT/CLARIAH-CZ, `http://hdl.handle.net/11234/1-5520` |
| 上游许可 | **CC BY 4.0**（已核实 LINDAT 记录页与 ELG 目录） |
| 要求 | 署名作者与仓库；本包在 `PART1` 第 7 节已列出引用 |

## 3. spaCy 与 en_core_web_md（→ MIT）

| 项 | 内容 |
|---|---|
| 用途 | 分词、词性、依存句法分析（角色矩阵与骨架提取的基础） |
| 上游 | Explosion AI，`en_core_web_md` 3.7.1 |
| 上游许可 | **MIT** |
| 说明 | 本包**不分发**模型文件，需按 `requirements.txt` 自行安装 |

## 4. 语料

| 文件 | 上游 | 许可 | 说明 |
|---|---|---|---|
| `data/corpus2/1_wiki_big.txt` | 英文维基百科 | **CC BY-SA 4.0** | 随包；再分发需署名维基百科贡献者并同样 CC BY-SA |
| `data/corpus4/19_movie_chat.txt` | OPUS / OpenSubtitles 系影视对白 | 版权归各字幕作者，**不可再分发** | **已从本包移除**。影视对白的评测数字（骨架演化 0.191 等）保留在文档中，如需复现请自行从 OPUS 获取 |
| 其余 `corpus*` | HuggingFace 各数据集 | 各自许可 | 未随包，仅记录于 `DATA_MANIFEST.md` |

## 5. 论文与文献

`PART1` 第 7 节、`PART3` 第 7 节列出的论文仅作**引用与对照**，本包未复制其正文、图表或代码。
其中 Tree Transformer、Tree-based Attention、Word Importance Dataset 三处的作者/年份曾在本项目历史记录中写错，已在 `PART1` 更正并标注。

---

## 6. 一句话总结

- 只要**代码** → MIT。
- 要**文档与图** → CC BY 4.0，署名即可。
- 要 **`data/` 里的知识图谱派生数据** → CC BY-SA 4.0，必须相同方式共享。
- 要**影视对白语料** → 本包没有，请自行向上游取得授权。
