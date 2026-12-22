# 中文问答系统 | BM25 + mT5

输入中文问题，从段落库检索候选资料，再用 google/mt5-small 生成短答案。默认按排名最多尝试 3 段，返回首个能在对应原文中找到的非空答案。无匹配时返回空字符串。原文匹配不能保证答案正确，也可能过滤掉正确的改写。

## 复现检索实验

使用 Python 3.12，无第三方依赖。在仓库根目录运行以下命令。

```sh
python -m zipfile -e data.zip data
python retrieval.py data/train.json data/dev.json
```

按 Notebook 的规则去掉空字段后，984 条验证记录中保留 983 条。训练和验证段落合并去重得到 14,884 段。索引只读取段落，验证问题用作查询。该任务假定正确段落已入库，按原文完全一致计算命中。

| 方法 | Hit@1 | Hit@3 | Hit@5 |
| --- | ---: | ---: | ---: |
| TF-IDF | 446 | 635 | 697 |
| BM25 | 477 | 662 | 728 |

表中为命中题数。两种方法共用中文单字、相邻双字和英文数字词项。TF-IDF 是重新实现的对照组，与旧版 Notebook 的 jieba 字符串分词及词表上限不同。以上结果仅衡量检索。

## 训练与回答

1. 在 Google Colab 打开 [中文 Notebook](chinese_qa_system.ipynb) 或 [English notebook](chinese_qa_system_english.ipynb)，启用 GPU。两份 Notebook 均内置检索代码。
2. 解压 data.zip，按提示上传 train.json 和 dev.json。使用自己的 Drive 保存检查点。运行第 02 节重建 qa_index.pkl，仅加载自己生成的索引。
3. 运行训练或恢复自己的 checkpoints/best。仓库未附模型权重。
4. 第 05 节用给定段落评估阅读能力。第 06 节默认对前 10 题做端到端演示。调用 `evaluate_pipeline(val_records)` 计算完整验证集的严格答案匹配率与非空回答比例。

长段落仍受 512 个输入 token 限制。生成上限为 64 个新 token。尚未验证新策略对端到端准确率的影响。
