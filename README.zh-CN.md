# SpliceShare 中文说明

**已知组织和一个基因的几条转录本，各条转录本预计占这个基因读数的多少？** SpliceShare 用外显子结构预测这些比例。名字中的 Splice 指剪接路径，Share 指每条转录本的份额。配套论文为 *Presenting annotated splice junctions in transcriptional order improves recurrent prediction of within-gene isoform read fractions*。[English README](README.md)

## 用 HSPB6 跑一次预测

以下命令会克隆仓库，并在 Linux 上使用 Python 3.12 和 CPU 运行示例。三份训练好的模型权重随包提供。

```bash
git clone https://github.com/dawangran/SpliceShare.git
cd SpliceShare
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints.txt ".[test]"
spliceshare --demo
```

**输入。** 一个基因、正链或负链、候选转录本各自的外显子起止坐标，以及一个组织名称。示例使用负链基因 HSPB6 和组织 `renal pelvis`（肾盂）。坐标从 1 开始，两端都计入。模型自动按转录方向排列事件。[输入 JSON](examples/hspb6.json)

**计算。** 对每条转录本，程序依次编码起点、各剪接连接和终点。每个事件含四个几何数值，经线性层投影为 32 个数，再结合事件类型和组织。模型把局部事件得分与 GRU 读取整条路径得到的分数相加。最后在同一基因的候选转录本之间做 softmax，得到加起来为 1 的比例。[HSPB6 中文逐步计算图（PDF）](docs/hspb6-walkthrough-zh.pdf) · [公式与数值](docs/model.md)

**输出。** HSPB6-201、HSPB6-202 和 HSPB6-203 的预测比例分别约为 **83.38%、7.00% 和 9.61%**。表格同时给出三个独立训练种子各自的预测，最后一列是平均值。这个比例描述三条候选之间的组成。基因的总表达量需要另外测量。[可核对的逐种子输出](examples/hspb6.expected.tsv)

## 换成自己的基因

按示例 JSON 填入同一基因的 2–32 条不同外显子路径，尽量给全要比较的候选。用下列命令查看可用的 21 个训练组织，并将预测写入 TSV。改变候选集合时，模型会重新计算基因跨度和各转录本所占比例。

```bash
spliceshare --list-tissues
spliceshare --input examples/hspb6.json --tissue "renal pelvis" > hspb6.tsv
```

## 复现论文实验

模型学习的是转录本在基因内的相对比例。论文的主对照在训练和评估时都打乱内部剪接连接的顺序，并使用相同架构和训练预算。按转录方向读入连接后，预测误差 JSD 在 ENCODE 留出测试集相对下降 **4.07%**，在 GTEx 成人肺外部验证中相对下降 **4.12%**。去掉组织标签的有序模型在两个队列中误差均略低，因此现有结果对“连接顺序有帮助”的支持强于对组织特异效应的支持。[完整比较](paper/performance.tsv) · [配对区间](paper/paired_jsd.tsv)

在项目根目录执行以下命令可核验随库数据、重新训练模型并生成结果。复现从处理后的计数和参考结构开始。[数据来源与复现步骤](docs/reproduction.md)

```bash
bash scripts/reproduce.sh --check
bash scripts/reproduce.sh
python scripts/check_results.py results
bash scripts/reproduce_revision.sh results
```

在原顺序对照之外，另固定三套打乱方案，各用三个种子重新训练。ENCODE 和 GTEx 肺中，各自九组比较均为有序模型的平均 JSD 更低。两名肾区配对供体是另一个预测问题。取所有候选路径时，模型预测肾区间变化的平均绝对误差为 2.67 个百分点，零变化基线为 1.66 个百分点。[新增顺序对照](docs/permutation-sensitivity.md) · [肾区基线与逐基因分母](docs/diagnostics.md)

## 软件引用

Dawn. *SpliceShare*（0.2.0 版，计算机软件）。使用本项目发表结果时，请注明实际使用的提交或发布版本。[引用信息](CITATION.cff)

## 许可证

Dawn 将原创代码和三份预训练 GRU 权重以 MIT 许可证发布。ENCODE、GTEx 和 GENCODE 数据沿用各来源的使用条件。论文图表和配套图解属于单独的稿件材料。[MIT 许可证](LICENSE) · [适用文件与第三方数据来源](docs/reuse.md)
