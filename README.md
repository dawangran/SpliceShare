# SpliceShare

[中文说明](README.zh-CN.md)

SpliceShare predicts each transcript's fraction of the reads assigned to retained candidates of its gene from its annotated splice path and a tissue label. This repository contains the code, pretrained models and processed data for the manuscript *Presenting annotated splice junctions in transcriptional order improves recurrent prediction of within-gene isoform read fractions*.

The predicted fractions sum to one within the supplied candidate set. A 9,507-parameter GRU reads splice junctions in transcriptional order. The paper tests whether that order matters by training a second GRU on the same events with the internal junctions shuffled.

![HSPB6 transcript paths, model scores and predicted renal pelvis fractions](paper/figure1_model.png)

## Run a prediction

Clone the repository and use Python 3.12 on a CPU. The example and all three trained checkpoints are bundled with the Python package.

```bash
git clone https://github.com/dawangran/SpliceShare.git
cd SpliceShare
python -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints.txt torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints.txt ".[test]"
spliceshare --demo
```

The example scores the three GENCODE v29 **HSPB6** candidates in **renal pelvis**. The command prints a TSV with one column for each training seed (17, 29, 43) and their arithmetic mean.

| Transcript | GENCODE ID | Predicted fraction, mean of three seeds |
| --- | --- | ---: |
| HSPB6-201 | ENST00000004982.5 | 0.83384 |
| HSPB6-202 | ENST00000587965.1 | 0.07004 |
| HSPB6-203 | ENST00000592984.6 | 0.09612 |

For a different gene, copy the example JSON. Supply one gene ID, its strand (`+` or `-`), and 2–32 distinct transcript paths. Give each transcript an ID and its exons as **1-based, inclusive** coordinate pairs on the same chromosome. Each path can contain at most 64 events including its start and end. Include the complete candidate set you wish to compare. Changing this set can change both the gene span used to encode coordinates and the denominator of the predicted fractions. The following commands list all 21 tissue labels and score a JSON file. [Example input](examples/hspb6.json) · [Reference output](examples/hspb6.expected.tsv)

```bash
spliceshare --list-tissues
spliceshare --input examples/hspb6.json --tissue "renal pelvis" > hspb6.tsv
```

## Reproduce the paper

From a fresh checkout with the dependencies installed, run the following commands. The benchmark starts at the processed count matrices and reference paths. Training and external evaluation run on CPU using local inputs. The script writes new fits, metrics and reports under `results/`. [Data provenance, settings and expected results](docs/reproduction.md)

```bash
python -m pytest -q
bash scripts/reproduce.sh --check
bash scripts/reproduce.sh
python scripts/check_results.py results
bash scripts/reproduce_revision.sh results
```

The primary comparison holds the architecture, initialization seeds and training budget fixed. Lower Jensen–Shannon divergence (JSD) indicates a prediction closer to the observed within-gene fractions.

| Evaluation | Donors | Measurable genes | Ordered GRU JSD | Shuffled GRU JSD | Ordered minus shuffled JSD (95% paired interval) |
| --- | ---: | ---: | ---: | ---: | --- |
| ENCODE held-out genes and donors, 20 tissues | 8 | 1,838 | 0.2182 | 0.2274 | −0.00925 [−0.01092, −0.00775] |
| GTEx adult lung, frozen ENCODE models | 6 | 682 | 0.1923 | 0.2006 | −0.00827 [−0.01093, −0.00579] |

The ordered model reduced JSD relative to its shuffled control by 4.07% in ENCODE and 4.12% in GTEx lung. The ordered GRU trained without tissue labels achieved slightly lower JSD in both evaluations. These results support using junction order to predict relative usage in the evaluated cohorts. Evidence for tissue-specific changes is limited. The model assigns the same prediction to donors with the same transcript set and tissue. [All six model results](paper/performance.tsv) · [Paired comparisons](paper/paired_jsd.tsv) · [Figure 2](paper/figure2_performance.png)

## Repository guide

Across three additional transcript-specific permutation maps, mean ordered-minus-shuffled JSD ranged from −0.00940 to −0.00855 in ENCODE and from −0.00942 to −0.00808 in GTEx adult lung. All nine additional map–seed pairs favoured ordered input in each panel. For the two paired renal donors, mean absolute error of the predicted within-donor change was 2.67 percentage points, compared with 1.66 for predicting zero change across all candidates. [Permutation sensitivity](docs/permutation-sensitivity.md) · [Renal and locus diagnostics](docs/diagnostics.md)

| Location | Contents |
| --- | --- |
| [Model and example calculations](docs/model.md) | How transcript coordinates become events, GRU inputs, scores and gene-level fractions |
| [Model source](isoform_study/model.py) | Ordered GRU, local additive model and order-independent controls |
| [Prediction source](isoform_study/predict.py) | Input validation, feature encoding, checkpoint loading and ensemble inference |
| [Benchmark inputs](benchmark/) | ENCODE counts and fixed splits, harmonized GTEx counts, accessions and checksums |
| [Paper figures and tables](paper/) | Manuscript figures and machine-readable reference results |
| [Tests](tests/) | Preparation, model, inference and evaluation checks |

## Citation

Dawn. *SpliceShare* (version 0.2.0) [Computer software]. Include the commit or release used in your analysis. [Citation metadata](CITATION.cff)

## License

Dawn licenses the original code and all three pretrained GRU checkpoints under MIT. The processed benchmark and annotations retain their upstream terms. The manuscript figures and tables are outside this grant. [MIT License](LICENSE) · [Covered files and data sources](docs/reuse.md)
