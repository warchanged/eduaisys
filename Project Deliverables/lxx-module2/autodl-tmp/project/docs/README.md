# 初中历史题目知识点溯源与相似题推荐
## 基于语义分析和关键词匹配的中文题目知识点溯源——以初中历史为例

---

## 项目概述

本项目为硕士毕业设计，研究如何将一道初中历史题目自动关联到对应的知识点（KP溯源），
并基于溯源结果推荐相似题目。

**核心创新**：
1. 面向初中历史领域的标准化知识点数据集（KP + Atom两级结构）
2. 双路融合溯源模型（TF-IDF语义路 + BM25关键词路）
3. 基于检索+生成的双路相似题推荐

---

## 项目结构

```
project/
├── kp_dataset/              # 知识点数据集（6册全量）
│   ├── kp_ALL.jsonl         # 全122个KP
│   ├── atoms_ALL.jsonl      # 全282条Atom事实单元
│   ├── kp_7s/7x/8s/...      # 各册独立KP文件
│   ├── atoms_7s/7x/...      # 各册独立Atom文件
│   └── dataset_summary.json # 数据集统计摘要
│
├── data/
│   ├── raw/
│   │   ├── topic_kp_mapping.json   # topic→KP映射表（127条）
│   │   ├── topic_kp_mapping.csv    # 映射表（Excel可读）
│   │   ├── questions_labeled.jsonl # 全984题+KP标注
│   │   └── questions_no_kp.jsonl   # 无KP覆盖的72题
│   └── splits/
│       ├── questions_train.jsonl   # 训练集（609题）
│       ├── questions_dev.jsonl     # 验证集（108题）
│       └── questions_test.jsonl    # 测试集（115题）
│
├── experiment/
│   ├── results/
│   │   ├── exp1_tfidf_results.json    # TF-IDF实验结果
│   │   ├── exp2_bm25_results.json     # BM25实验结果
│   │   ├── exp3_fusion_results.json   # 双路融合实验结果
│   │   └── experiment_summary.json    # 三模型对比汇总
│   └── figures/
│       ├── exp_comparison.png         # 对比图表
│       └── exp3_alpha_search.png      # α超参搜索曲线
│
├── src/
│   ├── utils.py                 # 分词、BM25、评测指标
│   ├── build_kp_corpus.py       # 构建KP检索语料
│   ├── exp1_tfidf.py            # 实验一：TF-IDF基线
│   ├── exp2_bm25.py             # 实验二：BM25基线
│   ├── exp3_fusion.py           # 实验三：双路融合
│   ├── generate_report.py       # 生成汇总报告和图表
│   ├── build_all.py             # KP数据集构建（6册合并）
│   ├── build_dataset_7s1.py     # 七上KP+Atom源数据
│   ├── kp_atoms_7x.py           # 七下KP+Atom源数据
│   ├── kp_atoms_8s.py           # 八上KP+Atom源数据
│   ├── kp_atoms_8x.py           # 八下KP+Atom源数据
│   ├── kp_atoms_9s.py           # 九上KP+Atom源数据
│   ├── kp_atoms_9x.py           # 九下KP+Atom源数据
│   ├── topic_kp_mapping_raw.py  # 映射表源数据
│   └── step1_pdf_parser.py      # PDF课本解析脚本
│
└── docs/
    ├── README.md                     # 本文件
    ├── 构建过程记录_完整版.txt          # 第3章数据集构建参考
    ├── 实验记录_第一阶段基线.md         # 第5章实验参考
    └── STEP1_README.md               # PDF解析使用说明
```

---

## 数据集说明

### KP数据集（kp_dataset/）

| 册次 | KP数 | Atom数 |
|------|------|--------|
| 七年级上 | 32 | 88 |
| 七年级下 | 21 | 52 |
| 八年级上 | 19 | 43 |
| 八年级下 | 17 | 31 |
| 九年级上 | 17 | 31 |
| 九年级下 | 16 | 37 |
| **合计** | **122** | **282** |

**KP格式**（每行一条JSON）：
```json
{
  "kp_id": "KP_8S1_01_001",
  "name": "鸦片战争",
  "type": "事件",
  "time_span": "1840—1842年",
  "places": ["广东沿海","南京"],
  "people": ["林则徐"],
  "dynasty_or_period": "晚清",
  "aliases": ["第一次鸦片战争"],
  "scope": {"grade":8,"semester":"上","unit":"第一单元","lesson":"第1课"},
  "summary": "...",
  "keywords": ["鸦片战争","1840年","英国","虎门销烟","南京条约"],
  "anchor_text_refs": []
}
```

### 题目数据集（data/）

来源：2022年全国各省中考历史真题（`2022_junior_middle_classification_std.json`）
原始题目数：1056题，经topic→KP映射后得984题有效标注。

**标注题目格式**：
```json
{
  "tid": 1,
  "content": "题干文本",
  "choices": ["A","B","C","D"],
  "ans": 0,
  "type": 0,
  "origin": "2022年广东",
  "analysis": "解析文本",
  "topic_id": 41,
  "topic_name": "鸦片战争",
  "kp_ids": ["KP_8S1_01_001","KP_8S1_01_002"],
  "kp_names": ["鸦片战争","《南京条约》及其影响"],
  "mapping_relation": "partial"
}
```

---

## 实验结果（第一阶段基线）

### 测试集对比（115题）

| 指标     | TF-IDF | BM25   | **双路融合** |
|----------|--------|--------|------------|
| Hit@1    | 0.5391 | 0.5217 | **0.5478** |
| Hit@3    | 0.6435 | **0.6609** | 0.6522 |
| Hit@5    | **0.7130** | 0.6957 | **0.7130** |
| NDCG@5   | 0.6087 | 0.5945 | **0.6121** |
| MRR      | 0.6153 | 0.6058 | **0.6215** |

**最优配置**：双路融合，α=0.8（TF-IDF:BM25 = 8:2），推理6.92ms/题

---

## 快速复现

```bash
# 1. 安装依赖
pip install scikit-learn numpy matplotlib

# 2. 运行实验（在src/目录下）
cd src/
python exp1_tfidf.py     # 约1秒完成
python exp2_bm25.py      # 约15秒完成（含参数搜索）
python exp3_fusion.py    # 约20秒完成（含α搜索）
python generate_report.py  # 生成汇总图表

# 3. 结果保存在 experiment/results/ 和 experiment/figures/
```

**注意**：src/ 中的脚本默认从 `/mnt/user-data/outputs/` 读取数据，
本地运行需修改 `DATA = Path("...")` 为实际路径。

---

## 待完成（后续实验）

- [ ] MacBERT多标签分类微调（预期Hit@1 60%+）
- [ ] 双路融合升级版（MacBERT语义路 + BM25关键词路）
- [ ] 消融实验
- [ ] 相似题推荐（Sentence-BERT + FAISS）
- [ ] 评测指标完善（ROUGE / BLEU）

---

*教材版本：人教版义务教育教科书·历史（2024/2025版）*
*题目来源：2022年全国中考历史真题*
