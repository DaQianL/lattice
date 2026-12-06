# 第一部分 · 已经打通的路

> Lattice：用「显式语义角色 + 统计关系函数」替代 Transformer 的 QKV 注意力，做**输入侧的信息压缩与逻辑骨架提取**。
> 本部分只写**已经实现、已经测过、可以复现**的东西。没打通的部分在第三部分，踩过的坑在第二部分。

- 整理时间：2026-12-06
- 工程根目录：原始开发目录 `D:\XinHeCore`；本仓库是它的完整副本，路径已改为相对根目录自动定位
- 复现脚本：`tools/m01…m09`，指标 `metrics/*.json`，图 `figures/*.png`，日志 `logs/*.log`
- 全文数字均来自本次重跑；与历史会话报告不一致的地方，逐条标注。

---

## 0. 一句话定义与定位

| 项 | 内容 |
|---|---|
| 名字 | **Lattice**（2026-12-04 23:27 由用户定名，取代此前的临时名「脉络」） |
| 主张 | 不用神经网络隐空间 + QKV 注意力；改用**显式语义角色矩阵 + 统计关系函数**做词与词的关联建模、信息筛选与逻辑骨架提取 |
| 当前成品 | **信息压缩机 / 前置信息提取器**：输入英文段落 → 输出逻辑骨架、逐词信息权重、多档压缩文本、结构提示词 |
| 目标定位 | 给传统 LLM 做前置信息提取与压缩（用户 12-04 00:10 的判断：「取长补短，节约算力」）；日常简单问答系统为后续目标，**尚未实现** |
| 状态 | 前半段（输入侧）可用；后半段（生成）未打通，见第三部分 |

---

## 1. 词向量：81 维 = 37 + 32 + 6 + 6

词表 39,690 词（英文，词频来自自建语料统计，见 `code/build_fields.py`、`code/fetch_corpus.py`）。

| 段 | 维数 | 内容 | 来源 |
|---|---|---|---|
| 角色/词类/形态 | 37 | 18 个语义角色位（施事、受事、当事、致事、主事、与事、客事·分事、数量·程度、工具、材料、方式、时间、处所、方向·源点·终点、范围、原因、目的、谓词）+ 8 个词类位（指称位、陈述位、描摹位、状貌位、关系位、数量位、指代位、助语位）+ 11 个形态位（基本形、群体/复数、已然/完成、持续/进行、经历、三单一致、比较级、最高级、被动/处置、名物化/连接、疑问/否定） | 人工定义 + 规则/统计填充（`build_fields.py`、`forms.py`、`word_forms.json`） |
| 语义 | 32 | ConceptNet 300 维语义向量经 PCA 压到 32 维 | `kg_sem_vec.npy` + `PC8`（形状 300×32） |
| 画像 | 6 | 69 维（37+32）标准化后线性投影 69→6 + ReLU | `Wp/bp`（存于 `relfn_mlp_sentfeat.npz`） |
| 句特征 | 6 | 词在句子层面的统计特征 | `word_sent_feat.npy`（`build_sent_feat.py`） |

合计 **81 维**。拼接代码在 `code/analyze_sentence_mlp.py` 第 51–57 行。

> **诚实标注**：`analyze_sentence_mlp.py` 里变量名叫 `BASE45`、`sem8`，实际是 69 维和 32 维 —— 早期 45/8 维方案遗留的命名错误，不影响计算，但会误导读代码的人。

---

## 2. 核心算法

### 2.1 角色矩阵（`code/role_matrix.py`）

把 spaCy 依存标签归并成 13 类结构角色，构造 one-hot 矩阵 `M (n×13)`：

```
SUBJ 主语 / PRED 谓语 / OBJ 宾语 / COMP 补语 / ADV 状语 / MOD 定语 /
CLAUSE 从句 / CONN 连词 / PREP 介词 / AUX 助动词 / DET 冠词 / PUNCT 标点 / OTHER 其他
```

角色信息量先验 `BETA`（手工，未拟合）：

```
SUBJ 1.00  PRED 1.00  OBJ 0.90  COMP 0.70  CLAUSE 0.65  ADV 0.55
MOD 0.45   CONN 0.20  OTHER 0.20  PREP 0.10  AUX 0.10  DET 0.05  PUNCT 0.00
```

成品压缩用的是同一套角色，但权重表不同（见 2.6）。

### 2.2 关系函数 f_k（`code/build_relfn_mlp_sentfeat.py`）

**任务**：给定两个词的 81 维向量，判断它们属于哪一类逻辑关系。

```
f(v_i, v_j) = MLP([v_i ; v_j])          162 → 128 → 64 → 4（ReLU）
类别：因果 / 目的 / 承接 / 无关系
参数量：29,380
```

**训练数据**（`data/kg_pairs.json`，由 `build_paper_kb.py`、`build_relfn.py` 从 ConceptNet 与 ATOMIC 抽取）：

| 关系类 | ConceptNet 关系 | ATOMIC 关系 | 三元组数 |
|---|---|---|---|
| 因果 | `/r/Causes`、`/r/CausesDesire`、`/r/Entails` | `xEffect`、`Causes` | 57,071 |
| 目的 | `/r/UsedFor`、`/r/MotivatedByGoal` | `xIntent` | 26,708 |
| 承接 | `/r/HasSubEvent` | `HasSubEvent` | 6,877 |
| 合计 | | | **90,656** |

负样本：等量随机词对（排除已知正样本）。**留出 20% 的「整词」**（词不出现在训练集），测跨词泛化。
样本权重 = 类别稀释（`(max/cnt)^0.5`）× IDF 权重（功能词对 ×0.3，clip 到 [0.2, 3.0]）。
训练：Adam，lr 0.002，batch 512，40 epoch，numpy 手写（无 PyTorch）。

**结果**（`metrics/m01_relfn.json`，`figures/fig01`、`fig02`、`fig14`）：

| 模型 | 留出准确率 |
|---|---|
| 多数类基线（永远猜「无关系」） | 0.5000 |
| 双线性 51 维 | 0.5058 |
| 双线性 51 维（预测画像） | 0.6550 |
| 双线性 75 维（预测画像） | 0.6894 |
| MLP 75 维 | 0.7256 |
| MLP 75 维加宽（512/256） | 0.7144 |
| MLP 8 类 | 0.6529 |
| MLP 语义 7 类 | 0.6445 |
| **MLP 81 维 + 句特征（现用）** | **0.7311** |

现用模型各类召回：因果 0.5932、目的 0.5508、**承接 0.3813**、无关系 0.8943。
混淆矩阵（行=真实，列=预测，留出 61,448 条）：

| | 因果 | 目的 | 承接 | 无关系 |
|---|---|---|---|---|
| 因果 | 12,022 | 3,656 | 372 | 4,217 |
| 目的 | 2,196 | 4,676 | 195 | 1,423 |
| 承接 | 457 | 403 | 750 | 357 |
| 无关系 | 1,952 | 1,057 | 238 | 27,477 |

> 承接召回低是数据问题：承接三元组只有 6,877 条（占 7.6%），且 ConceptNet 的 `HasSubEvent` 噪声大（样例：`act → audience`、`abandon → begins`）。

### 2.3 句子级词权重（`code/analyze_sentence_mlp.py` 的 `analyze()`）

1. 对句内每对词算 `f_k` 原始分，得 `Sraw[k] (n×n)`，k ∈ {因果, 目的, 承接}。
2. 句内按类标准化后 sigmoid 到 [0,1]，得 `S[k]`。
3. **句内调制系数 α_k**（`compute_alpha`）：统计每类「原始分 > 1.0」的边数 × 这些边的均值，开方压缩后归一；若有连接词，则 `α = 0.25·α_函数 + 0.75·α_连接词`（条件/转折/让步都归到因果类）。
4. 合成一张图 `G = Σ_k α_k · S[k]`，功能词边 ×0.2，列归一后做 **TextRank 特征向量中心性**（d=0.85，12 次迭代）。

数学形式：

```
w_i = (1-d)/N + d · Σ_j ( w_j · G[j,i] / Σ_l G[j,l] )        d = 0.85
G[j,i] = Σ_k α_k · σ( (f_k(v_j,v_i) − μ_k) / σ_k ) · 𝟙[非功能词]
```

### 2.4 分句切分（`code/relations.py` 的 `split_clauses`）

分句 = 逻辑单元，是骨架的节点。规则：

1. 只按句末标点 `. ! ? ; …` 切粗段，**逗号不切**（否则 `clothes, shoes, bags` 会被拆成三段）。
2. 段内按依存细分：`advcl / conj / acl:relcl / parataxis / ccomp`。
   - 前置 `ccomp` 可切；**后置 `ccomp` 是宾语从句，不切**。
   - `let/make/have/help/get` 的 `ccomp/xcomp` 不单独成段。
3. 无谓语的段并回相邻段（列举项、状语、同位语不该独立成句）。
4. 段尾连词归到下一段。

### 2.5 骨架图（`code/skeleton.py`）

**节点** = 分句，带：区间文本、中心词、词性、角色、3 维权重、相对位置区间。
中心词优先级：实义动词 > 名词 > 形容词 > 副词 > 助动词（`let/make/have/get/be/do` 降级）。

**边** = 区间关系，6 类：因果 / 目的 / 承接 / 条件 / 转折 / 让步。判定顺序：

1. **连接词优先**（`_find_conn` 的 STRICT 表，只收无歧义词；故意不收 `to / for / lest / provided`）。
2. 无连接词时，两个中心词之间的 `f_k` 分数必须 **≥ FN_THRESH = 1.5** 才连边，否则不连（宁缺毋滥）。

**角色标注**：按关系类型与位置映射（因果：前=原因 后=结果；目的：前=动作 后=目的；承接：前=先行 后=后续；条件：前=条件 后=结果；转折：前=让步 后=转折；让步：前=让步 后=主句），无边的节点标「陈述」。

**输出三种形态**：控制台骨架、JSON、**结构提示词**（给 LLM 用）。

### 2.6 成品压缩（`code/serve_ui.py` 的 `analyze_text()`）

成品**不用**训练出来的词权重，改用规则权重：

```
score(t) = 角色权重[role] × 词频修正 × 代词降权 × 冠词介词降权
角色权重：PRED 1.00 / OBJ 0.90 / COMP 0.80 / SUBJ 0.75 / CLAUSE 0.65 /
          ADV 0.55 / MOD 0.45 / CONN 0.20 / OTHER 0.20 / PREP 0.10 / AUX 0.10 / DET 0.05 / PUNCT 0
词频修正：非动词按 IDF 的 z 值做 ±30% 窄幅修正（clip 到 [0.70, 1.30]）
代词 ×0.40（代词是旧信息）
冠词/介词 ×0.6（动词小品词 out/up 不降）
```

**必保词**（保证压缩后仍成句）：各区间中心词 + 边上的连接词 + 核心论元（`nsubj/nsubjpass/csubj/obj/dobj/iobj/attr/oprd`），**代词不算必保**。

**依存闭包**（`close_deps`）：若某词的 head 被删且该词不是独立成分（`nsubj/obj/ROOT/conj/cc/mark` 等），则一并删除 —— 避免出现 `carrying done` 这种悬空碎片。

**多档输出**：50% / 30% / 20% / 10%，按「必保优先，其余按分数」取词，再按原顺序输出。档位下限受必保词数量约束（实测 10% 档实际保留 21.6%）。

**命令行**：`code/compress.py`（`--ratio`、`--out`、`--skeleton`）；**网页**：`code/serve_ui.py` + `code/experiments/view10.html`，由 `启动面板.bat` 启动。

---

## 3. 从收到消息到产出回复：完整设计流程

设计意图（用户 12-04 20:20 / 12-05 21:43 / 12-05 22:03 的原始表述，AI 形式化）：

```
【已实现】收到消息
   │
   ├─ 1. 分词 + 依存分析（spaCy en_core_web_md）
   ├─ 2. 取 81 维词向量（39,690 词表；OOV → 零向量）
   ├─ 3. 角色矩阵 M (n×13)                      ← 位置只用来定位，不携带信息
   ├─ 4. 分句切分 → 逻辑区间（节点）
   ├─ 5. 词对关系函数 f_k → 区间关系（边）+ 连接词定类型
   ├─ 6. 骨架图：节点/边/角色 → 骨架串 + 结构提示词
   ├─ 7. 逐词信息权重（成品用规则权重；实验版用 TextRank+α）
   └─ 8. 压缩：必保词 + 依存闭包 + 多档比例 → 压缩文本
   │
   ▼
【未实现】产出回复（第三部分详述）
   ├─ 9.  由输入骨架 + 语义 → 预测「回复骨架」（骨架演化，实验失败：m05）
   ├─ 10. 逐词递归填充：候选召回 → 逻辑约束 × 语义相似度 × 权重排序 → 选词
   │        每填一个词，句子的权重函数/骨架发生微小偏移 → 重新约束下一个词
   └─ 11. 输出回复
```

**为什么「位置不携带信息」是这套设计的地基**（用户 12-05 22:03 明确纠正 AI）：

- 位置 `t = i/(n-1)` 只用于**定位区间**与**判断谁在谁前面**（因果/承接的方向）；
- 「这个词携带多少信息」必须由**角色**决定，不由位置决定。
- 本次重跑证实了这一点（`metrics/m03_role_position.json`，`figures/fig06`、`fig07`）：

| 预测目标 = 句内 TextRank 权重（260 句，4,412 词，留出 52 句） | 留出 Spearman ρ |
|---|---|
| 位置 t | **0.0277** |
| 句法角色 13 维 | 0.5057 |
| 语义角色 18 维 | 0.5594 |
| 句法 + 语义 31 维 | 0.6023 |
| 句法 + 语义 + 新颖分 32 维 | 0.6194 |

位置分箱检验（20 句叠加，句内归一化）：10 个位置箱的总权重均值在 0.31–0.51 之间波动，标准差 0.28–0.41；位置与总权重的相关系数 **r = 0.0208**。即：**位置上的权重均值是平的，方差很大 —— 位置不携带信息**。

> **诚实标注**：这个实验的目标变量是系统自己算出来的 TextRank 权重，不是真人标注，所以它证明的是「系统内部一致地不使用位置」，不是「真人认为位置不重要」。真人标注上的检验见 4.2。

---

## 4. 实现效果与测试数据

### 4.1 骨架提取（`metrics/m04_skeleton.json`，`figures/fig08`）

**评测集**（本次新建，可复现）：从维基语料随机抽句，句长 8–25 词。

- **A 集**（200 句）：恰好含 1 个无歧义连接词，金标准 = 该连接词的关系类型。
- **A2 子集**（107 句）：再用依存分析确认「该连接词确实引导从句或并列」（`dep_ ∈ {mark, cc}` 或引导 `advcl/conj/parataxis`）。排除 `before the events`、`later interspersed`、`instead learns` 这类把连接词当介词/副词用的句子 —— 它们的金标准本身不成立。
- **B 集**（200 句）：不含任何连接词，用来测「无连接词时是否强行连边」。

| 变体 | A 关系命中 | A 分句正确 | A 骨架可用 | A2 关系命中 | A2 分句正确 | A2 骨架可用 | B 污染率 |
|---|---|---|---|---|---|---|---|
| **当前实现** | 0.605 | 0.585 | 0.585 | **0.869** | **0.832** | **0.832** | 0.429 |
| 连接词表放宽（+to/for/as/provided…） | 0.470 | 0.585 | 0.460 | 0.645 | 0.832 | 0.626 | 0.429 |
| 分句退回「按逗号切」 | 0.660 | 0.490 | 0.485 | 0.692 | 0.579 | 0.579 | 0.429 |
| 去掉 FN_THRESH=1.5 | 0.605 | 0.585 | 0.585 | 0.869 | 0.832 | 0.832 | **1.000** |

- 「骨架可用」= 关系类型命中 **且** 恰好切成 2 段。
- **A2 上的 83.2% 与历史会话里报告的「约 83%」吻合**；A 上的 58.5% 是因为金标准不干净。
- 三个消融分别对应三次真实踩坑（见第二部分 #14 #15 #16）。
- **仍存在的问题**：B 集污染率 0.429 —— 49 句多分句里有 21 句在没有任何连接词的情况下被判出关系。`FN_THRESH = 1.5` 还不够严。

### 4.2 词重要性模型（`metrics/m02_wordimp.json`，`figures/fig03`–`fig05`）

**A. 自标种子集**（`data/wordimp/seed_news_10.json`，10 段说明文，529 词，75 个重要词）
24 维特征（13 角色 + 5 词性 + IDF/专名/数字/位置/句长）+ Ridge，留一段交叉验证：

| 指标 | 值 |
|---|---|
| 10 折平均 Spearman ρ | **0.5367 ± 0.0259** |
| 只用角色先验（不训练） | 0.3517 |

**B. Word Importance Dataset**（50 段，2,861 词，真人排序标注；标签 `y_i = 1/平均名次`）
特征消融（留出 20% 段）：

| 特征 | 留出 ρ |
|---|---|
| 只有 TF | **−0.3146** |
| 角色 + IDF + 词性 | 0.5023 |
| + TF | 0.5014 |
| + 专名 + 数字 | **0.5090** |

单项解释力（全部 50 段）：角色 0.4086、专名 0.2192、IDF 0.2073、数字 0.1169、**TF −0.2973**。
→ **重复出现的词反而被真人认为不重要**（TF 为负相关），这是一个反直觉但稳定的发现。

**残差**（`figures/fig04`，+ENT 特征，留出段 582 词）：

| 指标 | 值 |
|---|---|
| 残差均值 | +0.0012 |
| 残差标准差 | 0.1777 |
| 预测值标准差 / 真值标准差 | 0.0941 / 0.1942 |
| 最高分位（最重要 10% 的词）平均残差 | **−0.3920** |

→ 模型把预测**整体压缩**了，而且**系统性低估最重要的那批词**。这是当前词重要性模型最实在的缺陷。

### 4.3 成品压缩效果（`metrics/m06*.json`，`figures/fig10`、`fig12`）

**Word Importance Dataset，30 段可对齐**（另 20 段因 spaCy 分词与数据集分词不一致被跳过），调用成品接口的四档压缩：

| 目标档 | 实际保留 | 标注词召回 | 标注词精确 | 真人 top-20% 召回 | 真人 top-20% 精确 | 随机期望召回 |
|---|---|---|---|---|---|---|
| 50% | 38.4% | 0.5943 | 0.4185 | 0.5829 | 0.3022 | 0.2006 |
| 30% | 26.9% | 0.4289 | 0.4389 | 0.4068 | 0.3052 | 0.2006 |
| 20% | 22.1% | 0.3709 | 0.4732 | 0.3591 | 0.3399 | 0.2006 |
| 10% | 21.6% | 0.3669 | 0.4845 | 0.3530 | 0.3501 | 0.2006 |

- 10% 档降不下去：必保词 + 依存闭包兜底，实际保留 21.6%。
- **必保词保留率**（20% 档，301 个必保词）：**90.4%**。
- 基线「只删功能词」（保留 51.8% 的词）：召回 0.93，精确 0.3656。

**同一批数据，只看打分不看必保机制**（`m06c`，保留每段前 20% 的词）：

| 打分方式 | 标注词召回 | 标注词精确 | top-20% 召回 | top-20% 精确 |
|---|---|---|---|---|
| **成品规则权重** | 0.1950 | 0.2235 | **0.1949** | 0.1949 |
| 24 维 Ridge（按段留一训练） | 0.5314 | 0.5976 | **0.5186** | 0.5186 |
| 随机基线 | — | — | 0.20 | 0.20 |

> **这是本次整理最重要的负面发现**：成品的规则权重在「保留前 20%」这个口径上**几乎等于随机**（0.195 vs 0.20）；压缩机的召回主要来自**必保词（骨架成分）这一结构先验**，不是来自词权重本身。而训练权重（留段 Ridge）明显有效（0.519）。
> 也就是说：12-05 把训练权重换成规则权重的决定（理由见第二部分 #12）在信息筛选上是**退步**。

**历史口径复现**（`m06b`，自标 10 段，6 段可对齐）：

| 口径 | 召回 | 精确 |
|---|---|---|
| 历史会话报告（12-05） | 0.779 | 0.550 |
| Ridge 留一段训练（本次重算） | **0.7643** | **0.5931** |
| Ridge 全量训练再评测（乐观偏差） | 0.8660 | 0.6699 |
| **成品规则权重** | **0.4887** | **0.3875** |

→ 历史报告的 77.9%/55.0% 复现成功，它对应的是**留一段训练的 Ridge**，**不是当前成品**。当时没有标注这个口径差异。

**实际压缩样例**（`data/sample_text.txt`，91 词 → 17 词，18.7%，`metrics/sample_text_compressed.txt`）：

| 原句 | 骨架 | 20% 压缩结果 |
|---|---|---|
| The game began development in 2010 , carrying over a large portion of the work done on Valkyria Chronicles II . | 单句(began) | game began development carrying. |
| While it retained the standard features of the series , it also underwent multiple adjustments , such as making the game more forgiving for series newcomers . | 承接(先行:retained → 后续:underwent) | While retained features underwent adjustments game. |
| Character designer Raita Honjou and composer Hitoshi Sakimoto both returned from previous entries , along with Valkyria Chronicles II director Takeshi Ozawa . | 单句(returned) | designer returned. |
| A large team of writers handled the script . | 单句(handled) | team handled script. |
| The game 's opening theme was sung by May 'n . | 单句(sung) | theme sung. |

→ 压缩后**能读懂骨架，但细节（专名、修饰语）大量丢失**；单句压缩到 20% 时几乎只剩「主语+谓语+宾语」。

### 4.4 参数量与算力

| 部件 | 结构 | 参数 |
|---|---|---|
| 关系函数 MLP（现用） | 162 → 128 → 64 → 4 | **29,380** |
| 语义降维 PC8 | 300 × 32 | 9,600 |
| 画像投影 | 69 → 6 + bias | 420 |
| 角色/词类相容先验表 | 18×18 + 8×8 | 388 |
| 词重要性 Ridge | 23 维 → 1 | 23 |
| **合计** | | **39,811** |

> 历史会话里报的是 39,813（词重要性按 24 维算），实际 `train_seed.featurize` 是 13+5+5 = **23 维**。
> 训练成本：关系函数 40 epoch 在 12 万样本上，numpy 单进程 **48.5 秒**（`metrics/m09_train_curve.json`）。全部训练与推理都在 CPU 上完成，没有用 GPU。

### 4.5 训练曲线（新发现）

`figures/fig14`、`metrics/m09_train_curve.json`：40 epoch 重训（不覆盖磁盘权重）：

| epoch | 训练 loss | 训练准确率 | 留出准确率 |
|---|---|---|---|
| 1 | 89,462 | 0.7214 | 0.7139 |
| **6** | 64,731 | 0.7803 | **0.7429（峰值）** |
| 16 | 54,936 | 0.8165 | 0.7428 |
| 26 | 50,070 | 0.8305 | 0.7358 |
| 40 | 45,582 | 0.8428 | **0.7311** |

→ **留出准确率在第 6 轮就到峰值，之后一路下降**：现用模型（0.7311）是「训练 40 轮、已经过拟合」的结果。**早停可白拿约 +1.2 个点**（0.7429）。训练 loss 曲线与留出曲线的分叉是标准的过拟合信号。

---

## 5. 图与数据索引

| 图 | 文件 | 内容 | 来源 |
|---|---|---|---|
| 图 1 | `figures/fig01_relfn_confusion.png` | 关系函数留出集混淆矩阵 | m01 |
| 图 2 | `figures/fig02_relfn_variants.png` | 关系函数各版本准确率 vs 多数类基线 | m01 |
| 图 3 | `figures/fig03_loo_rho.png` | 词重要性留一段交叉验证各折 ρ | m02 |
| 图 4 | `figures/fig04_residual.png` | **训练残差图**：预测 vs 真人、残差分布、残差随真实重要性的系统偏差 | m02 |
| 图 5 | `figures/fig05_feature_ablation.png` | 特征消融 + 单项解释力 | m02 |
| 图 6 | `figures/fig06_role_vs_position.png` | 位置 vs 角色 vs 语义预测权重；拟合出的角色 β | m03 |
| 图 7 | `figures/fig07_position_bins.png` | **函数图像**：权重随句内位置的分箱曲线（均值±标准差） | m03 |
| 图 8 | `figures/fig08_skeleton_eval.png` | 骨架提取 A / A2 / B 三组指标 + 三个消融 | m04 |
| 图 9 | `figures/fig09_skeleton_evo.png` | 骨架演化：MLP vs 多数类基线（维基 / 电影） | m05 |
| 图 10 | `figures/fig10_compress_curve.png` | 压缩率–召回 / 精确曲线 + 随机与去功能词基线 | m06 |
| 图 11 | `figures/fig11_weight_library.png` | 词库级权重 v3 vs v4 散点 + v4 重尾分布（弃用证据） | m07 |
| 图 12 | `figures/fig12_rule_vs_ridge.png` | 规则权重 vs 训练权重（保留前 20%） | m06c |
| 图 13 | `figures/fig13_attn_bias.png` | 结构偏置注意力训练曲线（无偏置 vs +λ·f_k） | m08 |
| 图 14 | `figures/fig14_train_curve.png` | **关系函数训练曲线**：loss / 训练准确率 / 留出准确率 | m09 |

指标文件：`metrics/m01_relfn.json`、`m02_wordimp.json`、`m03_role_position.json`、`m04_skeleton.json`、`m05_skeleton_evo.json`、`m06_compress.json`、`m06b_seed_eval.json`、`m06c_rule_vs_ridge.json`、`m07_weight_library.json`、`m08_attn_bias.json`、`m09_train_curve.json`。

---

## 6. 代码清单（`code/`）

**成品（当前在用）**

| 文件 | 作用 |
|---|---|
| `analyze_sentence_mlp.py` | 81 维词向量重建、关系函数前向、句子级 TextRank 权重、词对关系边表 |
| `skeleton.py` | 骨架图：节点/边/角色/骨架串/结构提示词 |
| `relations.py` | 24 类关系规则表、连接词表、分句切分 `split_clauses` |
| `role_matrix.py` | 13 类角色映射、角色矩阵、角色先验 β |
| `serve_ui.py` | 成品接口 `analyze_text()`（规则权重 + 必保词 + 依存闭包 + 四档压缩）+ 本地 HTTP 服务 |
| `compress.py` | 命令行压缩器 |
| `experiments/view10.html` | 网页面板（输入框、骨架、分句、词权重、压缩视图、结构提示词） |
| `启动面板.bat` | 启动脚本（端口 8780） |
| `train_seed.py` | 24 维（实为 23 维）词重要性特征 + Ridge + 留一段交叉验证 |

**数据与模型构建**

`build_fields.py`（37 维角色/词类/形态）、`forms.py`、`build_forms.py`、`build_priors.py`（角色/词类相容先验）、`build_paper_kb.py`（ConceptNet/ATOMIC → 三元组）、`build_sent_feat.py`（句特征）、`build_svd.py` / `build_svd_kg.py`（已弃用的 SVD 路线）、`fetch_corpus.py` / `fetch_more.py`（语料抓取）、`pipeline.py`、`analyze.py`、`query_field.py`、`analyze_sentence.py`（早期 75 维版句子分析）。

**关系函数各版本（训练脚本）**

`build_relfn.py`（24 类规则版）、`build_relfn_sem.py`、`build_relfn_bilinear.py`（双线性，37 维特征集扫描）、`build_relfn_51.py`、`build_relfn_51_pred.py`、`build_relfn_75_pred.py`（双线性 75 维，0.6894）、`build_relfn_mlp.py`（MLP 75 维）、`build_relfn_mlp_wide.py`、`build_relfn_mlp_8cls.py`、`build_relfn_mlp_semcls.py`、**`build_relfn_mlp_sentfeat.py`（现用，81 维）**。

**权重与验证**

`build_weight.py`、`build_weight_unified.py`、`_v2`、`_v3`、`_v4`（词库级权重，**全部弃用**）、`verify_unified.py`、`weight_curve.py`、`check_position_effect.py`、`role_experiment.py`、`verify_wordimp.py`、`verify_wordimp2.py`、`verify_wordimp3.py`、`train_importance.py`。

**生成与骨架演化（失败实验）**

`prep_skel_pairs.py`、`train_skeleton_mlp.py`、`explore_skeleton_trans.py`、`generate_demo.py`、`prep_attn_bias.py`、`train_attn_bias.py`。

---

## 7. 引用的论文与数据

### 7.1 本项目实际依赖的数据/工具（已核实）

| 资源 | 引用 | 用途 |
|---|---|---|
| ConceptNet 5.5 | Speer, Chin & Havasi (2017). *ConceptNet 5.5: An Open Multilingual Graph of General Knowledge.* AAAI 2017, pp. 4444–4451. arXiv:1612.03975 | 语义向量（300 维）与关系三元组来源 |
| ATOMIC | Sap et al. (2019). *ATOMIC: An Atlas of Machine Commonsense for If-Then Reasoning.* AAAI 2019 | `xEffect / xIntent / HasSubEvent` 三元组 |
| Word Importance Dataset | Osuský, A. & Javorský, D. (2024). *Word Importance Dataset.* LINDAT/CLARIAH-CZ, hdl:11234/1-5520；出自学士论文 *Predicting Word Importance Using Pre-Trained Language Models*（Charles University, UFAL） | 真人词重要性标注（50 段，每段约 60 词，5 个领域，标注者对**最多 10%** 的词排序） |
| spaCy `en_core_web_md` 3.7.1 | Honnibal et al. (2020). *spaCy: Industrial-strength Natural Language Processing in Python.* | 分词、依存分析、词性 |
| TextRank | Mihalcea & Tarau (2004). *TextRank: Bringing Order into Text.* EMNLP 2004 | 图中心性词权重 |

> **数据集使用上的两点如实说明**：
> ① 该数据集设计上只标注每段**最多 10%** 的词，而本项目的「真人 top-20% 重要词」是按标注值取前 20%（含大量 `y=0` 的未标注词），两者口径不同；
> ② 数据集官方文档注明「因标注工具缺陷，部分条目重复」，本项目**没有去重**。

### 7.2 与本项目主张直接相关的文献（已核实）

| 文献 | 与本项目的关系 |
|---|---|
| Levy & Goldberg (2014). *Neural Word Embedding as Implicit Matrix Factorization.* NIPS 2014, 2177–2185 | 立论：词向量本质是显式统计量的分解 —— 「把关系摆到明面上」的合法性依据 |
| Levy & Goldberg (2014). *Dependency-Based Word Embeddings.* ACL 2014 | 用依存上下文替代线性窗口，是「角色位」思路的前身 |
| Baroni, Dinu & Kruszewski (2014). *Don't count, predict!* ACL 2014 | 计数 vs 预测的系统对比 |
| Turney & Pantel (2010). *From Frequency to Meaning.* JAIR 37:141–188 | 向量空间语义综述 |
| Baroni & Lenci (2010). *Distributional Memory.* CL 36(4):673–721 | word-link-word 三阶张量，与本项目「词 × 角色 × 关系」最接近的工作 |
| Nickel, Tresp & Kriegel (2011). *RESCAL.* ICML 2011, 809–816 | 双线性关系模型 `e_sᵀ W_r e_o`，对应本项目的双线性关系函数（已弃用） |
| Yang et al. (2015). *DistMult.* ICLR 2015 | 对角双线性，只能建模对称关系 |
| Coecke, Sadrzadeh & Clark (2010). *Mathematical Foundations for a Compositional Distributional Model of Meaning.* arXiv:1003.4394 | DisCoCat：语法结构 = 张量收缩，「不取平均」的理论出处 |
| Banarescu et al. (2013). *Abstract Meaning Representation.* LAW@ACL 2013 | 句级语义图标准，本项目的边表可对齐它 |
| Palmer, Gildea & Xue (2010). *Semantic Role Labeling.* Morgan & Claypool | 语义角色标签体系来源 |
| Tenney, Das & Pavlick (2019). *BERT Rediscovers the Classical NLP Pipeline.* ACL 2019 | 「信息在但不可读」—— 本项目立论的最强证据 |
| Kim et al. (2017). *Structured Attention Networks.* ICLR 2017 | 用图结构约束注意力（本项目 attention bias 实验的参照） |
| Shaw, Uszkoreit & Vaswani (2018). *Self-Attention with Relative Position Representations.* NAACL 2018, 464–468 | 关系感知自注意力，本项目 attention bias 实验的直接对照 |
| Hashimoto, Alvarez-Melis & Jaakkola (2016). *Word Embeddings as Metric Recovery in Semantic Spaces.* TACL 4:273–286 | 「词向量均值不在数据流形上」—— 生成侧「不能平均」的理论依据 |
| Mu & Viswanath (2018). *All-but-the-Top.* ICLR 2018 | 词向量各向异性，均值偏向共同方向 |
| Holtzman et al. (2020). *The Curious Case of Neural Text Degeneration.* ICLR 2020 | top-p 采样出处（生成侧设想） |

### 7.3 传统架构里「结构进注意力」的相关工作（已核实，用于对照）

| 文献 | 说明 |
|---|---|
| Ahmed, Samee & Mercer (2019). *You Only Need Attention to Traverse Trees.* ACL 2019, 316–322 | 用注意力递归遍历依存树/成分树（常被称作 Tree Transformer） |
| Wang et al. (2019). *Tree Transformer: Integrating Tree Structures into Self-Attention.* EMNLP 2019 | 成分先验 `C ⊙ softmax(QKᵀ/√d)`，无监督句法分析 |
| Shiv & Quirk (2019). *Novel Positional Encodings to Enable Tree-Based Transformers.* NeurIPS 2019, 12081–12091 | 树位置编码 |

> **纠错**：本项目早期讨论中把「Tree Transformer」记成「Shiv & Quirk 2019」，这是错的 —— Shiv & Quirk 做的是**树位置编码**；Tree Transformer 是 Ahmed et al. (ACL 2019) 与 Wang et al. (EMNLP 2019) 两篇不同的工作。

### 7.4 用户提供的 44 篇论文清单

2026-12-05 19:30，用户在对话中贴入一份 44 篇文献清单（分 A–H 八组：立论、可解释维度、双线性与张量、语言学张量语义、结构输出、稀疏与零标签、生成侧、中文），并要求逐篇总结成文档。**该清单的原始出处不是本项目**，本开源包只保留清单原文（见 `PART4_对话原文/对话原文_03.md` 中 12-05 19:30 一条），其中本项目**实际用到或直接对照**的已在 7.1–7.3 列出；其余条目**未逐一核实**，引用前请自行核对。

---

## 8. 人机贡献归属（如实标记）

| 部分 | 提出者 | 实现者 | 备注 |
|---|---|---|---|
| 「用显式统计概率替代注意力」的总体构想 | **用户** | — | 2026-12-03 21:44 的架构总方案 |
| 角色矩阵 → 词权重的链路（位置→角色→信息量） | **用户** | AI | 用户 12-05 22:03 明确纠正「位置不携带信息，只携带逻辑关系」 |
| 24 类关系函数 → 收敛到 3+1 类 | 用户提出 24 类 | AI 论证收敛 | 见第二部分 #4 |
| 关系函数用 MLP 而非双线性 | **用户拍板**（12-05 21:22「肯定是 MLP 啊，这个明显更准啊」） | AI 实现 | 双线性 0.6894 → MLP 0.7311 |
| 81 维词向量的具体构成（37+32+6+6） | AI 设计 | AI | 37 维角色/词类/形态是用户早期设想，语义维由 AI 加入 |
| 分句规则、骨架图、连接词表、FN_THRESH | AI | AI | 三处修正均由实验驱动 |
| 递归逐词生成 + 回复前后骨架变化 | **用户** | AI（仅做了失败实验） | 12-05 21:43 / 12-04 20:28 |
| 「先做信息压缩，再做生成」的优先级 | **用户**（12-06 12:08） | AI | 直接决定了成品形态 |
| 成品定位为「传统 LLM 的前置信息提取器」 | **用户**（12-04 00:10） | AI | |
| 全部代码（~40 个 Python 文件） | — | **AI** | |
| 语料与数据集的获取 | AI 建议 | **AI** | 用户要求「上到官方下到民间荤段子全都搜」 |
| 实验设计、评测脚本、指标计算 | AI | AI | 本开源包的 `tools/m01–m09` 全部由 AI 编写 |
| 词重要性标注（10 段自标种子集） | — | **AI**（AI 自己标注） | **不是真人标注**，这是「真人重要词」口径里的一个水分，见第二部分 #13 |
| 论文清单（44 篇） | 用户提供 | — | 出处非本项目 |
| 方向纠错（「说人话」「先回答不动手」「别自作主张」） | **用户** | — | 见第二部分 #25 |
| 「把中间记录都留着」「失败也要开源」 | **用户** | AI 执行 | 12-05 20:20 / 23:18 / 12-04 23:40 |

---

## 9. 复现方法

```bash
# 环境：Windows + Python 3.12 + numpy 1.26.4 + scipy 1.11.4 + spaCy 3.7.5 + en_core_web_md 3.7.1
# 复现实验另需 matplotlib
# ⚠ numpy 必须 < 2.0，否则 spaCy/thinc 无法导入

# 路径已在开源版改为自动定位仓库根目录（各脚本顶部的路径引导头 + LPATH），无需再改代码。
# 直接在本包根目录下执行：
python code/serve_ui.py 8780     # 网页面板（保持黑窗口不关），浏览器开 http://127.0.0.1:8780
python code/compress.py data/sample_text.txt --ratio 0.2 --skeleton
python code/skeleton.py "Because the road was closed, the bus was delayed." --prompt

# 复现实验（输出到本包 metrics/ 与 figures/；也可直接 python tools/run_all.py 全跑）
python tools/m01_relfn_eval.py        # 关系函数留出评估 + 混淆矩阵
python tools/m02_wordimp.py           # 词重要性 LOO + 特征消融 + 残差图
python tools/m03_role_position.py     # 位置 vs 角色
python tools/m04_skeleton_eval.py     # 骨架评测 + 三个消融
python tools/m05_skeleton_evo.py      # 骨架演化（失败实验）
python tools/m06_compress_eval.py     # 成品压缩评测
python tools/m06b_seed_eval.py        # 历史口径复现
python tools/m06c_rule_vs_ridge.py    # 规则权重 vs 训练权重
python tools/m07_weight_library.py    # 词库级权重诊断（弃用证据）
python code/train_attn_bias.py        # 结构偏置注意力（失败实验）
python tools/m08_attn_bias.py         # 解析上一步日志
python tools/m09_train_curve.py       # 关系函数训练曲线
python tools/export_dialog.py         # 导出第四部分对话原文
```

本次重跑日志全部在 `logs/`。数据清单与校验值见 `DATA_MANIFEST.md`（随包约 101 MB；未随包的原始语料与知识图谱缓存只记录大小与校验值）。

