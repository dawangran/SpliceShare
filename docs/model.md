# Predicting relative isoform usage from transcript structure

The manuscript *Presenting annotated splice junctions in transcriptional order improves recurrent prediction of within-gene isoform read fractions* asks whether the order of a transcript’s splice junctions helps predict its share of a gene’s reads. The model takes the complete set of annotated exon chains for one human gene and a tissue label. It returns one fraction per distinct chain. These fractions sum to one within the gene. All donors with the same gene annotation and tissue label receive the same prediction.

## Follow one gene from coordinates to fractions

HSPB6 has three distinct candidates in GENCODE v29. It lies on the minus strand, so transcription proceeds from higher to lower genomic coordinates. Start at the 5′ end, visit each junction in that direction, then finish at the 3′ end. A transcript with $n$ exons contributes $n-1$ junctions and two end events. J1, J2 and J3 label particular junctions in the figure. J3 appears first on the HSPB6-203 path because that transcript starts farther upstream. [Example exon coordinates](../examples/hspb6.json)

![Figure 1. The three HSPB6 paths, local and ordered scoring branches, and predicted renal-pelvis fractions.](../paper/figure1_model.png)

**1. Describe each event using four numbers.** Let $L$ and $U$ be the lowest and highest genomic coordinates across all candidate exons of the gene. Use one-based, inclusive exon coordinates. For coordinate $c$, its oriented position $d(c)$ is $(c-L)/\max(U-L,1)$ on the plus strand and $(U-c)/\max(U-L,1)$ on the minus strand. Each junction has donor and acceptor coordinates $(a,b)$. An end has $a=b$. Its input row is

$$
x = \left[d(a),\ d(b),\ \ln(1+|a-b|)/10,\ \ln(1+(U-L+1))/10\right].
$$

For HSPB6, $L=35{,}754{,}569$ and $U=35{,}758{,}079$. The 3,511 bp inclusive span is shared by its three candidates. J1 runs from 35,756,811 to 35,755,894. Its row is $[0.3613, 0.6225, 0.6822, 0.8164]$. The first two numbers locate J1 within this gene. The last two retain information about absolute size. Taking the logarithm compresses large distances, and dividing by ten gives the inputs a convenient scale. The value 0.8164 is a transformed length. [Feature construction](../isoform_study/prepare.py)

**2. Turn one row into 32 learned values.** Each of 32 units multiplies the four numbers by its own four weights, adds a bias, and applies the SiLU activation. The model adds a learned vector for the event type (5′ end, junction or 3′ end). A learned tissue embedding supplies a scale and offset for each component. If $v=\mathrm{SiLU}(Wx+b)+e_{\rm type}$, the vector entering both branches is $z=(1+\tanh(s_{\rm tissue}))\odot v+t_{\rm tissue}$. HSPB6-201 has four events, giving a $4\times32$ matrix.

**3. Score each transcript.** The local branch computes a scalar for each event using weights specific to its type. It adds both end scores and the mean junction score, using zero for the junction term on a single-exon path. The ordered branch uses a gated recurrent unit (GRU). Starting with 32 zeros, the GRU reads one event vector at a time. Its learned gates control how much of the previous state to retain. A dot product turns the final 32 values into a scalar. Both branches share their weights across candidates. In the seed-17 model, the local score for HSPB6-201 is −2.96626 and the GRU contributes +1.24712, giving a total score of −1.71914. [Scoring implementation](../isoform_study/model.py)

**4. Convert scores into a prediction.** For each seed, divide the exponential of each transcript score by the sum over all candidates, $p_i=\exp(s_i)/\sum_j\exp(s_j)$. In seed 17 the scores for HSPB6-201, -202 and -203 are −1.71914, −4.30842 and −4.12535. The three-fit prediction takes the arithmetic mean of the resulting fractions from seeds 17, 29 and 43. [Per-seed output](../examples/hspb6.expected.tsv)

| Candidate | Events in transcriptional order | Seed 17 | Three-fit mean | Observed reads in renal pelvis |
| --- | --- | ---: | ---: | ---: |
| HSPB6-201 | 5′, J1, J2, 3′ | 85.82% | 83.38% | 130/131 (99.24%) |
| HSPB6-202 | 5′, J1, 3′ | 6.44% | 7.00% | 1/131 (0.76%) |
| HSPB6-203 | 5′, J3, J1, J2, 3′ | 7.74% | 9.61% | 0/131 (0.00%) |

The major isoform was identified correctly in held-out donor ENCDO014CNM. Its fraction was underestimated by 15.86 percentage points. The zero-read candidate is included in the denominator. Percentages are rounded. [ENCODE donor record](https://www.encodeproject.org/human-donors/ENCDO014CNM/)

## Training and evaluation

- **Training targets.** IsoQuant counts from 157 eligible prenatal ENCODE long-read libraries were pooled by donor and tissue. Identical exon chains within a gene were merged and their counts summed. Eligible autosomal genes had 2–32 distinct paths and at most 64 events per path. Evaluated donor–tissue–gene observations had at least 20 assigned reads. Each observed target was the count of a candidate divided by the total count across candidates. Training minimized cross-entropy $-\sum_i q_i\ln p_i$ for these observed fractions $q_i$, giving each eligible donor–tissue–gene observation equal weight within a batch. Read depth determines measurement eligibility. Prediction requires only annotation and a known tissue. [ENCODE file accessions](../benchmark/encode/alignments.tsv) · [GENCODE v29](https://www.gencodegenes.org/human/release_29.html)
- **Splits and fitting.** Training used chromosomes 1–16 and 39 donors, validation used chromosomes 17–18 and eight other donors, and testing used chromosomes 19–22 and eight further donors. Only the intersection of each chromosome set and its assigned donors was used. The ordered tissue-conditioned GRU has 9,507 parameters. Each fit ran for eight epochs, sampling 4,096 gene–tissue groups per epoch, with AdamW at learning rate 0.002 and weight decay 0.0001. Evaluation used the final epoch. [Donor–tissue units](../benchmark/encode/units.tsv) · [Training implementation](../isoform_study/train.py)
- **Comparators.** The six predictors are uniform allocation, local additive scoring, unordered pooling, ordered GRU, tissue-independent ordered GRU, and a GRU retrained on shuffled junctions. The shuffle keeps the ends fixed and moves each junction together with its features. Each path uses the same deterministic permutation throughout training and evaluation. Some paths retain their original order.
- **Independent evaluation.** Frozen models were tested in adult GTEx v9 lung. A gene had to match across GENCODE v26 and v29 on all versioned transcript IDs, chromosome, strand and exon coordinates, with a count-matrix row for every transcript. After applying the depth filter, six donors and 682 genes contributed 2,887 observations. Lung was the only GTEx label matching the training vocabulary exactly. [GTEx long-read study](https://www.nature.com/articles/s41586-022-05035-y) · [GENCODE v26](https://www.gencodegenes.org/human/release_26.html)

## Interpreting the benchmark

The primary endpoint is Jensen–Shannon divergence (JSD, natural logarithms) between observed and predicted fractions, with zero indicating agreement. The secondary endpoints are mean absolute error across candidates and dominant-isoform agreement. When predictions tie for first place, agreement is the fraction of tied predicted winners that are also observed winners.

| Test panel | Donors | Genes | Observations | Ordered JSD | Shuffled JSD | Ordered − shuffled, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Prenatal ENCODE, 20 tissues | 8 | 1,838 | 26,339 | 0.2182 | 0.2274 | −0.00925 [−0.01092, −0.00775] |
| Adult GTEx lung | 6 | 682 | 2,887 | 0.1923 | 0.2006 | −0.00827 [−0.01093, −0.00579] |

Each seed’s metrics were averaged over genes in each donor–tissue unit, then over donors within tissue, then equally over tissues. The benchmark reports the mean of those **per-seed metrics**. Figure 1 reports a **mean of per-seed predictions** for one gene. Paired JSD intervals use 2,000 crossed, exponentially weighted donor and gene resamples with the tissue panel fixed. The shuffle was a follow-up comparison using one permutation per path. The intervals describe sampling variation for this split and permutation. [All six models](../paper/performance.tsv) · [Paired contrasts](../paper/paired_jsd.tsv) · [Metric aggregation](../isoform_study/report.py)

![Figure 2. Seed-level JSD, paired contrasts and gene-level differences in each GTEx lung donor.](../paper/figure2_performance.png)

Figure 1 uses a shared GRCh38 genomic scale for the negative-strand exon paths and compares predicted fractions with the held-out read counts. Run `python paper/plot_figure1.py` to render the figure from the bundled annotations, archived predictions and count matrix. [Plotting code](../paper/plot_figure1.py) Figure 2a joins runs with the same seed. Figure 2b shows ordered minus comparator JSD. Figure 2c summarizes per-gene differences in each donor after averaging paired differences across seeds. Boxes span the 25th–75th percentiles and whiskers the 10th–90th. Negative differences favour ordered input. The TSVs identify original result files in their source column. [Figure 2a seed scores](../paper/figure2_seed_jsd.tsv) · [Figure 2b intervals](../paper/paired_jsd.tsv) · [Figure 2c donor summaries](../paper/figure2_donor_jsd.tsv)

After a full benchmark run, redraw Figure 2 from that run’s ENCODE order-control reports and GTEx evaluation files. From the repository root, the following command writes a 400 dpi PNG and a vector PDF. Pass the directory supplied to the reproduction script if it differs from `results`. [Plotting code](../paper/plot_figure2.py)

```bash
python paper/plot_figure2.py --results results --output results/figures
```

The gains support prediction of baseline relative usage from annotated structure. The tissue-independent GRU had slightly lower JSD than the tissue-conditioned GRU in both panels (0.2165 and 0.1901), and directional agreement on changes between paired renal tissues was 49.7% across non-tied observations in two donors. Estimates apply to the evaluated annotations, read-assignment workflows and measurable genes. The study did not establish donor-specific regulation or causal effects of junction order. Adult validation of the tissue-conditioned model covers lung only.
