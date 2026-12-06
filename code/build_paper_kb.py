# -*- coding: utf-8 -*-
"""生成 Lattice 论文知识库：44 篇，每篇一个 md 文件，按 A-H 分组。"""
import os

OUT = r"C:\Users\Lenovo\OneDrive\Desktop\Lattice-论文知识库"

# (编号, 分类, 短名, 完整题录, 核心要点, 对Lattice的用处, 深度?, 来源链接)
PAPERS = [
# ===== A 立论：隐式也是显式 =====
(1,"A-立论","SGNS=隐式矩阵分解",
 "Levy & Goldberg (2014). Neural Word Embedding as Implicit Matrix Factorization. NIPS, 2177-2185.",
 "证明 SGNS（word2vec 的负采样训练）隐式分解一个词-上下文矩阵，元素是 PMI 减去一个全局常数（shifted PMI）。NCE 分解的则是 shifted log P(w|c)。用稀疏的 PPMI 矩阵直接表示词，在两项词相似度任务上超过 SGNS；用 SVD 精确分解 shifted PMI，词相似度上等价于或优于 SGNS，但类比任务仍略逊（推测因 SGNS 是加权分解、高频对权重大）。",
 "立论第一句就引它：显式矩阵分解与神经向量是同一件事的两面。你“把关系摆到明面上”的合法性来源——别人是隐式分解 PMI，你是显式定义有名字的格子。也解释为什么你的 PPMI 式统计（互信息、共现）不是土办法，而是有理论地位。",
 True,"https://papers.nips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization"),
(2,"A-立论","超参比模型重要",
 "Levy, Goldberg & Dagan (2015). Improving Distributional Similarity with Lessons Learned from Word Embeddings. TACL 3:211-225.",
 "系统比较计数模型与预测模型，结论：超参数选择（尤其上下文窗口、PMI 平移、负采样分布）对结果的影响大于模型架构本身。很多被认为“神经网络更优”的差距其实来自调参。",
 "解释你的统计路线为什么没输——瓶颈在参数不在架构。也提醒：37 维估计的稀疏平滑、负样本比例这些“超参”可能比换双线性更影响结果。",
 False,"https://aclanthology.org/Q15-1016/"),
(3,"A-立论","计数vs预测",
 "Baroni, Dinu & Kruszewski (2014). Don't count, predict! A systematic comparison of context-counting vs. context-predicting semantic vectors. ACL.",
 "在相同语料、相同评估任务下系统对比计数模型（基于共现矩阵+SVD）与预测模型（word2vec 类）。结论：预测模型总体略优但差距不大，任务不同各有胜负；计数模型在词相似度上很有竞争力。",
 "统计路线的直接辩护。引用它说明“不用神经网络”不是退而求其次，是两条等价路线。",
 False,"https://aclanthology.org/P14-1023/"),
(4,"A-立论","向量语义综述",
 "Turney & Pantel (2010). From Frequency to Meaning: Vector Space Models of Semantics. JAIR 37:141-188.",
 "向量空间语义的奠基性综述：从词频、共现矩阵、LSA 到 HAL，覆盖加权方案（tf-idf、PMI）、降维、相似度度量、评测任务。",
 "省半年翻文献。你做 37 维统计、PMI 降权、JS 距离、稀疏平滑时，先看这篇确认有没有更成熟的现成做法。",
 False,"https://www.jair.org/index.php/jair/article/view/10632"),
(5,"A-立论","词向量集中在少数方向",
 "Arora, Li, Liang & Ma (2016). A Latent Variable Model Approach to PMI-based Word Embeddings. TACL 4:385-399.",
 "提出词向量的生成模型：语料由“话语主题”随机游走生成，解释为什么词向量会集中在少数方向（各向异性），以及为什么类比任务上线性运算有效（POST 过程）。",
 "支撑你“均值落空区”和“各向异性”的观察。Mu & Viswanath 的 all-but-the-top 是它的工程后处理。",
 False,"https://aclanthology.org/Q16-1032/"),

# ===== B 37维：可解释维度与角色分布 =====
(6,"B-37维","Distributional Memory",
 "Baroni & Lenci (2010). Distributional Memory: A General Framework for Corpus-Based Semantics. Computational Linguistics 36(4):673-721.",
 "核心：一次性从语料抽取带权重的 word-link-word 三元组，构成三阶张量；从不同方向矩阵化得到不同任务需要的词表示。一个张量服务相似度、同义词、概念分类、动词选择限制、类比、关系分类、qualia 结构、概念属性、动词交替类等任务。TypeDM 张量含 30,686 词，未压缩 4GB，另提供随机索引压到 5K 维的版本。数据公开可下载。",
 "最接近你架构的已有工作，务必精读。相似点：显式 link 类型（≈你的 24 类关系）、word-link-word 三阶张量（≈你的词-关系-词）、一次统计多任务复用。差异点：它的 link 是通用句法/依存模式、维度事后可读；你的 37 维是先验命名（施事/时间/形态），且开头就为人类可读设计。它的张量数据可直接拿来当你的关系类型参照。",
 True,"https://marcobaroni.org/dm"),
(7,"B-37维","NNSE可人读维度",
 "Murphy, Talukdar & Mitchell (2012). Learning Effective and Interpretable Semantic Representations using an Unsupervised Log-linear Model. COLING.",
 "学习一个对数线性模型，产出约 3.5 万词的语义向量，维度可由人阅读解释（每个维度对应一个可命名的语义类）。",
 "与你的关键差异：它是学完再给维度命名（post-hoc），你是先验命名（施事/受事/时间…）。这条差异是你可解释性主张的核心论据。",
 False,"https://aclanthology.org/C12-1095/"),
(8,"B-37维","维度可解释性评测",
 "Fyshe et al. (2014). Interpretable Semantic Vectors from a Joint Model of Brain- and Text-Based Meaning. ACL.",
 "联合脑成像与文本训练语义向量，提出评估维度可解释性的方法：看维度是否能被人类类别标签/神经数据稳定预测。",
 "可直接搬来做你 37 维的验收——检验“施事位真的对应施事”不是靠你嘴说，而是有评测方法。",
 False,"https://aclanthology.org/P14-1050/"),
(9,"B-37维","稀疏化才可读",
 "Faruqui et al. (2015). Sparse Overcomplete Word Vector Representations. ACL.",
 "对预训练词向量做稀疏化（L1 正则 + 重构约束），得到过完备但稀疏的表示，维度变得可解释，在相似度与类比任务上保持或提升。",
 "与你做的 A 矩阵 L1 稀疏同源：稠密双线性学出的是统计伪相关，稀疏化后才可能读出“施事×谓词”。这篇是方法依据。",
 False,"https://aclanthology.org/P15-1186/"),
(10,"B-37维","word2vec基线",
 "Mikolov et al. (2013). Efficient Estimation of Word Representations in Vector Space (ICLR) + Distributed Representations of Words and Phrases (NIPS).",
 "CBOW 与 skip-gram，负采样/层次 softmax 加速。目标是用上下文预测词，得到稠密低维向量。",
 "必须能一句话说清区别：word2vec 学的是无类型的上下文共现（隐式、不可读）；你是显式有类型的角色概率，且带句法/形态结构。",
 False,"https://arxiv.org/abs/1301.3781"),
(11,"B-37维","依存上下文",
 "Levy & Goldberg (2014). Dependency-Based Word Embeddings. ACL.",
 "用词在依存树中的支配/被支配关系替代线性窗口作为上下文，得到的向量更聚焦语义相似性、较少功能词噪声。",
 "你 18 个角色位的直接前身——把“上下文”从位置窗口换成句法角色。引用它说明按角色统计是成熟思路的延伸。",
 False,"https://aclanthology.org/P14-2050/"),
(12,"B-37维","选择限制",
 "Resnik, P. (1996). Selectional Preference and Sense Disambiguation. (ACL workshop / SIGLEX).",
 "用动词-论元的共现统计计算“选择限制偏好”：某动词对某语义类的论元有多大倾向，用信息论量（如 KL 散度）度量。",
 "你的“角色比例分布”（一个词落在施事/受事/时间各多少）最早的形式化。整行归一、用概率而非硬标签，根在这里。",
 False,"https://aclanthology.org/P96-1030/"),

# ===== C 路径A：双线性与张量 =====
(13,"C-双线性","RESCAL",
 "Nickel, Tresp & Kriegel (2011). A Three-Way Model for Collective Learning on Multi-Relational Data. ICML, 809-816.",
 "三阶关系张量分解：每个实体一个向量 e，每种关系一个矩阵 W_r，打分 f(e_s, r, e_o) = e_s^T W_r e_o，展开即 Σ_i Σ_j w_ij e_s[i] e_o[j]。整体分解写作 X_k ≈ A R_k A^T，R_k 非对称（能建模非对称关系）。W_r 是满 r×r 矩阵；低秩分解把它压成 2×d×r 参数。论文强调集体学习（所有三元组共享实体表示）与效率，实验在实体解析等数据集上达到或超过当时 SOTA 且更快。",
 "你路径 A 的精确对应，也是你这次双线性实现的文献身份。f = v_i^T A_k v_j 就是 RESCAL；你说的“592 参数 = rank-8”即 RESCAL 的低秩设置；A 矩阵的非零元素就是 w_ij，能读“哪两个维度配在一起决定关系”。你 0.587 的结果不是方法错，是输入维度信息不够；RESCAL 用的是学到的稠密实体表示，你用的是冻结的 37 维统计分布。",
 True,"http://www.cip.ifi.lmu.de/~nickel/data/slides-icml2011.pdf"),
(14,"C-双线性","DistMult",
 "Yang et al. (2015). Embedding Entities and Relations for Learning and Inference in Knowledge Bases. ICLR. arXiv:1412.6575.",
 "RESCAL 的简化：把关系矩阵 W_r 限制为对角矩阵，打分 Σ_i w_i e_s[i] e_o[i]。参数量骤降，但只能建模对称关系（因为对角矩阵转置不变）。",
 "你最初那个“拼接特征 v_i⊙v_j 只乘同维”的实现，本质就是 DistMult——对角线，扔掉交叉项，而且天然无法判方向。用它解释你 0.606 那次为什么必然失败。",
 False,"https://arxiv.org/abs/1412.6575"),
(15,"C-双线性","ComplEx",
 "Trouillon et al. (2016). Complex Embeddings for Simple Link Prediction. ICML. arXiv:1606.06357.",
 "把实体和关系嵌入复数空间，打分取实部，能自然建模非对称关系（反关系就是共轭）。在不增加太多参数的前提下超过 DistMult。",
 "RESCAL 之外的备选：如果你嫌 37×37 矩阵参数多，复数域方案能用更少参数处理非对称（我打他 vs 他打我）。",
 False,"https://arxiv.org/abs/1606.06357"),
(16,"C-双线性","RotatE",
 "Sun et al. (2019). RotatE: Knowledge Graph Embedding by Relational Rotation in Complex Space. ICLR. arXiv:1902.10197.",
 "把关系建模为复平面上的旋转：t = e^{iθ} ∘ h。能建模对称/反对称/可逆/组合等多种关系模式。",
 "处理“关系组合性”的更高级方案——如果你想让“因A果B、因B果C”推出“因A果C”，旋转比双线性更合适。",
 False,"https://arxiv.org/abs/1902.10197"),
(17,"C-双线性","TransE",
 "Bordes et al. (2013). Translating Embeddings for Modeling Multi-relational Data. NIPS.",
 "关系=向量平移：h + r ≈ t，用 margin ranking loss 训练，负采样破坏三元组。",
 "你负采样方案（KG 正边 + 随机负对 + 类别稀释）的模板。也提醒：1-N scoring（固定 h,r 对所有 t 打分）能治你 92% 零标签的问题。",
 False,"https://papers.nips.cc/paper/5071-translating-embeddings-for-modeling-multi-relational-data"),
(18,"C-双线性","R-GCN",
 "Schlichtkrull et al. (2018). Modeling Relational Data with Graph Convolutional Networks. ESWC. arXiv:1703.06103.",
 "知识图谱上的图卷积：每种关系一个独立的权重矩阵，配基分解和稀疏正则处理关系过多。",
 "和你的 24 类结构同形：每类一个参数组 + 稀疏正则。可作为“24 类如何共享/独立”的工程参照。",
 False,"https://arxiv.org/abs/1703.06103"),

# ===== D 张量语义 =====
(19,"D-张量语义","DisCoCat",
 "Coecke, Sadrzadeh & Clark (2010). Mathematical Foundations for a Compositional Distributional Model of Meaning. arXiv:1003.4394.（发表于 Linguistic Analysis, Lambek Festschrift, 2010）",
 "把分布语义（向量空间）与组合语义（Lambek 前群语法）统一：语法类型归约被“提升”为范畴中的态射，把词的向量按句法结构做张量收缩，得到整句向量。关键性质：整句意义活在和词相同的单一空间里，因此任意两句可直接用内积比较。论文给出纯图示演算（diagrammatic calculus）展示信息如何在句中流动。把标量限制到布尔半环可退化为 Montague 式真值语义。",
 "“不取平均、按结构组合”的理论出处，直接支撑你的立场。你判据“施事行×谓词列”本质是张量收缩的一种特例。同时它的图示演算给了你一个可视化关系流的严谨框架——比你自己画的边表更有理论根。注意：它需要语法类型（类似你的 37 维角色位）才能收缩，这正是你坚持显式角色的理论依据。",
 True,"https://arxiv.org/abs/1003.4394"),
(20,"D-张量语义","形容词是矩阵",
 "Baroni & Zamparelli (2010). Nouns are Vectors, Adjectives are Matrices. EMNLP.",
 "把名词表示为向量、形容词表示为矩阵，复合“形容词+名词”用矩阵乘向量实现，而非相加或平均。实验优于加法模型。",
 "你“词类位 × 角色位”的最近亲——不同词类就该用不同数学对象处理，不是所有词一律一个向量。",
 False,"https://aclanthology.org/D10-1086/"),
(21,"D-张量语义","及物动词是张量",
 "Grefenstette & Sadrzadeh (2011). Experimental Support for a Categorical Compositional Distributional Model. EMNLP.",
 "在 DisCoCat 框架下做实验：及物动词建模为三阶张量，主语向量、宾语向量与之收缩得到短语句向量。",
 "你判据（施事×谓词×受事形成主谓宾结构）的实验先例。看它怎么构造动词张量、怎么评测。",
 False,"https://aclanthology.org/D11-1140/"),
(22,"D-张量语义","Frobenius解剖",
 "Sadrzadeh, Clark & Coecke (2013). The Frobenius Anatomy of Word Meanings I: Subject and Object Relative Pronouns. Journal of Logic and Computation.",
 "用 Frobenius 代数处理关系代词、复制/共享结构（主语关系从句、宾语关系从句）的张量语义。",
 "处理“关系从句/指代”这类你关系函数里的难点的数学工具。",
 False,"https://arxiv.org/abs/1305.3460"),

# ===== E 结构输出 =====
(23,"E-结构输出","Open IE",
 "Banko et al. (2007). Open Information Extraction from the Web. IJCAI.",
 "从大规模网页无监督抽取 (arg1, relation, arg2) 三元组，不预定义关系集合。",
 "输出三元组、不改写表示的开端——你“只输出边表、不改写词向量”这条生死线的先例。",
 False,"https://www.aaai.org/Papers/IJCAI/2007/IJCAI07-441.pdf"),
(24,"E-结构输出","句法约束OpenIE",
 "Angeli, Premkumar & Manning (2015). Leveraging Linguistic Structure for Open Domain Information Extraction. ACL.",
 "用依存句法与词性约束开放信息抽取，提高三元组质量。",
 "和你的“规则定骨架、函数只补语义”同路：结构先验先上，学习只做补充。",
 False,"https://aclanthology.org/P15-1031/"),
(25,"E-结构输出","AMR",
 "Banarescu et al. (2013). Abstract Meaning Representation for Sembanking. LAW@ACL.",
 "句级语义图标准：把句子表示为有向无环图，概念为节点，语义角色为边，忽略表面语序。",
 "你的稀疏边表可直接对齐 AMR 格式——这是“交出去给下游”时的标准接口，比自造 JSON 更容易被下游接受。",
 False,"https://aclanthology.org/P13-4012/"),
(26,"E-结构输出","SRL教科书",
 "Palmer, Gildea & Xue (2010). Semantic Role Labeling. Morgan & Claypool.",
 "语义角色标注的教科书：PropBank/FrameNet 体系、论元角色定义、标注方法与评测。",
 "你 18 个角色位的标签体系来源。定稿角色维度前先核对，别自己造词。",
 False,"https://www.morganclaypool.com/doi/10.2200/S00271ED1V01Y201005HLT008"),
(27,"E-结构输出","BERT重发现流水线",
 "Tenney, Das & Pavlick (2019). BERT Rediscovers the Classical NLP Pipeline. ACL, 4593-4601. arXiv:1905.05950.",
 "用 probing 量化 BERT 各层承载的语言信息：传统 NLP 流水线以可解释、可定位的顺序出现——词性 → 依存句法 → 命名实体 → 语义角色 → 共指。而且模型会动态修订：高层消歧信息会回头改低层判断。",
 "你整个立论最强的证据，别当反证：信息（词性、句法、语义角色）本来就在 BERT 里，但要靠 probing 才能读出来——正是“信息在但不可读”。你的架构主张是把它直接摆到明面上、省掉 probing 和 12 层堆叠。注意它第二条发现（动态修订）是你静态 37 维的短板，得承认。",
 True,"https://arxiv.org/abs/1905.05950"),
(28,"E-结构输出","CL与深度学习立场",
 "Manning (2015). Computational Linguistics and Deep Learning. TACL 3:701-707.",
 "立场文章：讨论语言学与深度学习的分工，主张结构化语言知识仍有价值。",
 "帮你把“替代 vs 旁路”的定位讲清楚——在论文里怎么措辞不容易被审稿人打。",
 False,"https://aclanthology.org/Q15-1025/"),
(29,"E-结构输出","结构化注意力",
 "Kim et al. (2017). Structured Attention Networks. ICLR.",
 "把图结构约束引入注意力，让注意力权重满足树/序列等结构先验。",
 "如果你把口径从“替代注意力”改成“约束注意力”，这是最佳参照——风险最低的发表路径。",
 False,"https://arxiv.org/abs/1702.00887"),

# ===== F 稀疏与零标签 =====
(30,"F-稀疏零标签","词频长尾",
 "Baayen (2001). Word Frequency Distributions. Kluwer.",
 "词频分布的经典专著：Zipf 定律、长尾、词汇量增长曲线、type-token 关系。",
 "你该看中位数而不是均值——KG 词频中位 50、均值 437，说明少数高频词拉高了均值。低频词才是失败的根源。",
 False,"https://link.springer.com/book/10.1007/978-1-4615-1349-3"),
(31,"F-稀疏零标签","ConvE 1-N打分",
 "Dettmers et al. (2018). Convolutional 2D Knowledge Graph Embeddings. AAAI. arXiv:1707.01476.",
 "用 2D 卷积做 KG 链接预测，关键贡献之一是 1-N scoring：固定 (h,r) 一次算所有 t，训练效率大幅提升，负采样更充分。",
 "直接治你 92% 零标签：别按“随机词对”逐个判，改成固定一端、对全词表打分，一次得到所有pair的分数。",
 False,"https://arxiv.org/abs/1707.01476"),
(32,"F-稀疏零标签","SemEval关系分类",
 "Hendrickx et al. (2010). SemEval-2010 Task 8: Multi-Way Classification of Semantic Relations between Pairs of Nominals.",
 "9 类名词间语义关系分类基准，类别严重不平衡，含 Other 类。",
 "你 24→4 收敛可对标的经典基准。看它的类别分布、评测指标（含 Other 的 macro-F1），别自己拍脑袋定标准。",
 False,"https://aclanthology.org/S10-1006/"),
(33,"F-稀疏零标签","TACRED",
 "Zhang et al. (2017). Position-aware Attention and Supervised Data Improve Slot Filling. EMNLP.",
 "大规模关系抽取数据集 TACRED，关系类别极度倾斜（大量 no_relation），引入位置感知注意力。",
 "你的“承接 6877 vs 因果 57071”是同类问题。看他们怎么处理倾斜与 no_relation。",
 False,"https://aclanthology.org/D17-1004/"),
(34,"F-稀疏零标签","FewRel",
 "Han et al. (2018). FewRel: A Large-Scale Few-Shot Relation Classification Dataset with State-of-the-Art Evaluation. EMNLP.",
 "少样本关系分类基准，每类只有极少标注样本。",
 "你“承接 6.9 千条”那类小类的参照——如果降权稀释仍不够，就得走 few-shot 路线（原型网络、度量学习）。",
 False,"https://aclanthology.org/D18-1514/"),

# ===== G 生成侧 =====
(35,"G-生成侧","语义空间度量恢复",
 "Hashimoto, Alvarez-Melis & Jaakkola (2016). Word Embeddings as Metric Recovery in Semantic Spaces. TACL 4:273-286.",
 "把词嵌入锚定到心理测量学的语义空间：词是欧氏语义空间中的点，点间距离=语义相似度。证明大规模语料的对数共现与语义相似度判断一致，符合欧氏空间假设；把词嵌入统一为“度量恢复”方法，与流形学习联系起来（随机游走产生的共现计数下，现有算法是一致的度量恢复）。提出直接的度量恢复算法，效果与 SOTA 持平。另构建序列补全、分类两个归纳推理数据集。",
 "“平均出不了真词”的理论依据：词是空间中的点，加权平均落在点与点之间，而那里没有词（不在数据流形上）。这也解释了均值偏向共同方向（各向异性）的问题。你生成侧必须走“候选词采样”而非“向量平均”，这篇文章给它数学根基。",
 True,"https://aclanthology.org/Q16-1020/"),
(36,"G-生成侧","线性类比何时成立",
 "Ethayarajh, Duvenaud & Hirst (2019). Towards Understanding Linear Word Analogies. ACL.",
 "分析词类比中线性运算（king-man+woman=queen）何时成立、何时失效，给出理论条件与偏差来源。",
 "界定你双线性/加权运算的适用域——不是所有语义关系都能线性组合，别把类比结论乱推广到因果。",
 False,"https://aclanthology.org/P19-1493/"),
(37,"G-生成侧","各向异性",
 "Mu & Viswanath (2018). All-but-the-Top: Simple and Effective Postprocessing for Word Representations. ICLR.",
 "发现预训练词向量分布高度各向异性（所有词挤在一个共同方向上），去掉若干主成分后，相似度与类比任务显著提升。",
 "你踩过的坑有名字：平均值偏向共同方向不是 bug，是词向量的通病。做词检索前先 all-but-the-top 预处理。",
 False,"https://arxiv.org/abs/1702.01417"),
(38,"G-生成侧","top-p采样",
 "Holtzman et al. (2020). The Curious Case of Neural Text Degeneration. ICLR. arXiv:1904.09751.",
 "指出最大似然/温度采样导致文本退化（重复、无聊），提出 nucleus sampling（top-p）：从累积概率超过 p 的最小词集中采样。",
 "你递归填写的采样策略直接引它——按概率抽签必须配 top-p，否则要么退化要么抽到空区。",
 False,"https://arxiv.org/abs/1904.09751"),
(39,"G-生成侧","TextRank",
 "Mihalcea & Tarau (2004). TextRank: Bringing Order into Texts. EMNLP.",
 "把文本建成图（词/句为节点，共现为边），用 PageRank 式特征向量中心性算节点权重，无监督、与语言无关。",
 "你权重函数的近亲：聚合关系图得到词权重（按连接加总）就是 TextRank 的思路。你 37 维冻结 + 关系画像两路输入，可与之对照。",
 False,"https://aclanthology.org/W04-3252/"),
(40,"G-生成侧","有限状态形态学",
 "Beesley & Karttunen (2003). Finite State Morphology. CSLI Publications.",
 "用有限状态转导器（FST）建模词形变化：词元 + 形态规则 → 具体词形，是工业级词形分析/生成的标准做法。",
 "你“37 维选形态、词形表写形态”的分工在这里有正式名字。要扩到多语言/复杂词形（尤其中文），FST 是正解。",
 False,"https://www.cs.toronto.edu/~karttunen/Publications/Book2003.html"),

# ===== H 中文 =====
(41,"H-中文","中文SRL特征",
 "Xue & Palmer (2004). Calibrating Features for Semantic Role Labeling. EMNLP.",
 "在 Chinese PropBank 上系统评测语义角色标注的特征模板（句法路径、谓词、位置、短语类型等）。",
 "中文侧角色消歧的特征基线。你中文分支真开工时，先复现这篇的特征集。",
 False,"https://aclanthology.org/W04-1223/"),
(42,"H-中文","CSDP语义依存规范",
 "中国中文信息学会. CSDP 中文语义依存图标注规范（含把字结构专章）.",
 "中文语义依存体系：定义语义角色与依存关系类型，专门处理把字句、被字句等汉语句式。",
 "你的角色位定义参照，尤其“把/被”这类英文没有的结构——CSDP 有现成标注体系，别自己造。",
 False,"https://www.cip-sc.org.cn/"),
(43,"H-中文","规则把字句SRL",
 "基于规则的把字句语义角色标注. CCL 2016.",
 "用句模 + 格框架 + 句式规则做把字句的语义角色标注（具体篇目待核对）.",
 "与你“规则定骨架”几乎同路。中文侧开工时优先读它，确认两条路线是否可合并。",
 False,"（篇目待核对）"),
(44,"H-中文","中文AMR",
 "中文 AMR / CAMR 系列（Li 等, 2019 前后）.",
 "中文句级语义图表示（Chinese AMR / CAMR），把中文句子表示为概念图（具体篇目待核对）。",
 "你中文侧边表的输出格式参照；核对具体篇目后再正式引用。",
 False,"（篇目待核对）"),
]

def fname(p):
    num, cat, short, *_ = p
    return f"[{num:02d}]-{short.replace('/','_')}.md"

def write_one(p):
    num, cat, short, cite, core, use, deep, url = p
    tag = "【重点·深度】" if deep else "【标准】"
    md = f"""# [{num:02d}] {short}  {tag}

**分类**：{cat}  
**题录**：{cite}  
**链接**：{url}

## 核心内容
{core}

## 对 Lattice 的用处
{use}
"""
    path = os.path.join(OUT, fname(p))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)

def write_index():
    lines = ["# Lattice 论文知识库 · 索引", "",
             "44 篇，按 A-H 分组。重点 6 篇：[1][6][13][19][27][35]。", "",
             "## 快速查表（哪方面不会就按分类找）", "",
             "| 号 | 分类 | 短名 | 一句话 |", "|---|---|---|---|"]
    for p in PAPERS:
        num, cat, short, cite, core, use, deep, url = p
        first = core.split("。")[0][:52]
        mark = " ★" if deep else ""
        lines.append(f"| {num} | {cat} | {short}{mark} | {first} |")
    lines += ["", "## 六个部件对应（重点六篇）", "",
              "| 部件 | 论文 |", "|---|---|",
              "| 立论 | [1] SGNS=隐式矩阵分解 |",
              "| 向量 | [6] Distributional Memory |",
              "| 关系函数 | [13] RESCAL |",
              "| 组合语义 | [19] DisCoCat |",
              "| 定位 | [27] BERT重发现流水线 |",
              "| 生成侧 | [35] 度量恢复 |",
              ""]
    with open(os.path.join(OUT, "00-索引.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))

if __name__ == "__main__":
    for p in PAPERS:
        write_one(p)
    write_index()
    print("已生成 %d 篇 + 索引 → %s" % (len(PAPERS), OUT))
