# Renal changes and locus-level order diagnostics

After the full study run, reconstruct these three tables from the per-observation results with

```bash
python -m isoform_study.revision_diagnostics --results results --output results/diagnostics
```

## Do the predicted fractions change in the observed direction?

For each ENCODE test donor and gene with ≥20 assigned reference reads in **both** renal regions, subtract each candidate's renal pelvis fraction from its renal cortex interstitium fraction. Predicted differences use each fit separately. Of 21,086 paired candidate observations, 10,207 had absolute observed change ≤10⁻⁷. The other 10,879 entered the primary sign score. A second analysis selected the 630 candidates with absolute observed change ≥0.10 (10 percentage points, inclusive with a numerical tolerance of 10⁻¹²). A predicted difference with magnitude ≤10⁻⁷ receives zero sign credit; otherwise a matching sign receives one. Average candidate scores within gene, gene scores within donor, then give equal weight to donors and training seeds. The raw candidate counts in the table are denominators for the filters. The score is a hierarchical mean. [Per-donor and per-seed results](../paper/renal_donor_diagnostics.tsv)

| Donor | Non-tied candidates (genes) | Ordered GRU direction agreement | Candidates with ≥10-point change (genes) | Ordered GRU direction agreement |
| --- | ---: | ---: | ---: | ---: |
| ENCDO014CNM | 3,667 (797) | 49.87% | 297 (183) | 46.27% |
| ENCDO378UAU | 7,212 (1,363) | 49.47% | 333 (216) | 48.15% |

The tissue-conditioned additive predictor uses the original fits trained on disjoint genes and donors. A zero-change predictor assigns zero difference to every candidate. As a direction reference, independently swap the two regional labels with probability one half for each gene's entire GRU change vector, keeping its magnitudes, ties and within-gene constraints. The same swap can be applied jointly to all donors for that gene. Since the score is linear in each candidate's sign credit, its exact expectation is ½ for a non-tied prediction and zero for a tied prediction. Expected absolute error under exchange is the mean of the errors for the observed and reversed orientations. No random draws or fits to the held-out donors enter either calculation. This descriptive reference supplies an expected score without a significance test.

| Predictor | Non-tied directional agreement | Agreement for ≥10-point changes | Mean absolute error of change, all candidates (percentage points) |
| --- | ---: | ---: | ---: |
| Ordered GRU | 49.67% | 47.21% | 2.67 |
| Local additive | 49.61% | 49.40% | 1.95 |
| Random orientation of the GRU contrast (expectation) | 50.00% | 50.00% | 2.67 |
| Zero change | 0.00% | 0.00% | 1.66 |

The absolute error averages |predicted difference − observed difference| using the same gene, donor and seed weights. Its “all” rows include observed ties. The TSV records errors in fraction units. The two donors afford a limited descriptive comparison, and the changes of candidates belonging to one gene sum to zero.

## How many loci had smaller, equal or larger JSD?

Pair ordered and original-map shuffled predictions on donor, tissue, versioned gene ID, seed and depth. Compute ordered minus shuffled JSD from the archived per-observation values. Average the three paired seed differences, then average donors within tissue and tissues within gene. Compare each resulting gene mean with zero before display rounding. This weights each gene once when counting the direction of the result. The separate lung donor summaries average over seeds for each gene within that donor. [Locus and donor counts](../paper/order_locus_diagnostics.tsv) · [Individual gene means and overlap indicators](../paper/order_gene_deltas.tsv)

| Panel | Genes with lower JSD | Equal JSD | Higher JSD | Distinct genes |
| --- | ---: | ---: | ---: | ---: |
| ENCODE test | 1,185 | 0 | 653 | 1,838 |
| GTEx lung | 429 | 0 | 253 | 682 |

There were 612 shared versioned gene IDs. The 70 further GTEx loci only met the observation requirements in that test panel. All evaluated genes lie on chromosomes 19–22, separate from the ENCODE training chromosomes. The six donor-specific lung gene counts sum to 2,887 observed donor–gene pairs.

## Cohort audit recorded in Additional file 1

S1 lists 193 distinct ENCODE alignment file accessions paired one-to-one with 193 experiment accessions in the screened set. The manifest identifies files and experiments. The study's pre-split quality screen evaluated all 193 files together, including the files later assigned to test donors. Of these, 157 passed, 25 had warnings and 11 were excluded. The source records were linked by accession, and all retained files matched the prepared donor/tissue table. Quality criteria and the recorded IsoQuant invocation are given below the S1 file table. The processed benchmark starts after these upstream steps.

S3 records the original 92 GTEx count columns. Seven cell-culture columns and 19 columns outside the native cDNA panel were excluded; 66 remained. The eight retained lung columns reflect six donors, including three technical runs for GTEX-14BMU. Counts were summed within each donor and tissue. S4 records 2,828 structurally eligible ENCODE test genes and the 1,050 that passed cross-release catalogue matching. After requiring sufficient lung read depth, 682 genes contributed to comparison. [GTEx source checksums and URLs](../benchmark/gtex/preparation.json)
