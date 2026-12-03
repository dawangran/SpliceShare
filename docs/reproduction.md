# Reproduce the ENCODE and GTEx benchmark

The benchmark starts with a frozen ENCODE count matrix and reference transcript paths. It fits all models on ENCODE, evaluates them on held-out ENCODE donors and chromosomes, then applies the same fitted weights to GTEx. Once the Python dependencies are installed, the full run works offline from this checkout.

## Run the study

Follow the Python 3.12 CPU installation instructions in the [README](../README.md#run-a-prediction). With that environment activated, run the following from the repository root.

```bash
bash scripts/reproduce.sh --check
bash scripts/reproduce.sh results
bash scripts/reproduce_revision.sh results
```

The second experiment command uses the completed original fits, trains nine additional shuffled GRUs and writes the paired renal and locus diagnostics. The expected map and seed results, per-transcript permutations and diagnostic denominators accompany the manuscript. [Map design and sensitivity results](permutation-sensitivity.md) · [Renal and gene-level comparisons](diagnostics.md)

The optional output directory defaults to `results/` in the checkout. A supplied relative directory is resolved from the directory where you launch the script. Use `PYTHON=/path/to/python` to select a specific interpreter. The checksum-only command uses the Python standard library. The full run uses two CPU threads and writes model weights, per-observation scores, tables and a comparison plot. Run the same command again to reuse completed fits after an interruption. For a second run after GTEx evaluation finishes, choose a new output directory.

The archived study used Python 3.12.12, PyTorch 2.9.1+cu128 with CPU tensors, NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3 and Matplotlib 3.10.7. The training configuration records code and input hashes, the PyTorch build, and the hyperparameters. Use the same versions for numerical comparison. A different build or CPU can change floating-point results.

## What the script computes

1. **Verify inputs.** Check SHA-256 of every file listed in `benchmark/SHA256SUMS`.
2. **Fit the ENCODE models.** The uniform predictor assigns equal mass to each isoform. The local additive model, unordered pooling model, ordered GRU and GRU without a tissue label each train independently from seeds 17, 29 and 43. The study fixes 8 epochs, 4,096 sampled gene–tissue cells per epoch, AdamW at learning rate 0.002, batch size up to 24 and a target padded-token budget of 8,192. It evaluates the final epoch for every fit.
3. **Evaluate held-out samples.** Train chromosomes are chr1–16, validation chr17–18 and test chr19–22. Donors are also disjoint across splits (39/8/8). Include genes with 2–32 distinct annotated candidates and at most 64 path events per candidate. A gene–donor–tissue observation requires at least 20 reads, summed over the gene's candidates. Within that observation the observed fraction for a candidate is its count divided by this sum. The predicted fractions come from a softmax over all candidates in the same gene.
4. **Train the order control.** Keep the start and end event fixed and permute internal junctions deterministically within each candidate transcript. Refit the same tissue-conditioned GRU from the same three seeds, with the same training settings and gene panel. The fixed permutation also applies to the held-out predictions. This gives 15 learned fits in total.
5. **Compute paired estimates.** Score each prediction using Jensen–Shannon divergence (JSD, natural logarithms), mean absolute error and top-1 agreement. The main JSD averages genes within each donor–tissue unit, donors within tissue, tissues, then seed scores. The paired comparison resamples genes and donors with shared exponential weights across models (2,000 replicates, seed 20261201). The reported difference is ordered GRU minus comparator. A negative difference means lower prediction error with the ordered GRU.
6. **Evaluate GTEx.** Pool technical libraries within donor and tissue and use only catalogue-complete held-out genes. The tissue input must match an ENCODE training label exactly. Lung is the matching tissue. The separate all-tissue result uses the uniform predictor and the GRU without a tissue label across all 13 GTEx tissues. GTEx supplies held-out observations and never enters a training loss.

## Expected results

These are reference values from the archived experiment. `groups` counts distinct gene–donor–tissue observations. Both rows average the three seed-specific evaluations.

| Evaluation | Donors | Genes | Groups | Ordered GRU JSD | Shuffled GRU JSD | Paired difference (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ENCODE test, 20 tissues | 8 | 1,838 | 26,339 | 0.21817 | 0.22742 | −0.00925 (−0.01092 to −0.00775) |
| GTEx matched lung | 6 | 682 | 2,887 | 0.19231 | 0.20057 | −0.00827 (−0.01093 to −0.00579) |

Compare your run with the frozen model summaries, paired contrasts and seed-specific ordered/shuffled JSDs in `paper/`. The check compares all 34 archived rows, requires exact support counts and prints individual discrepancies for numeric differences above 0.000001. The second command redraws manuscript Figure 2 using your own results. The archived PNG was rendered with Matplotlib 3.9.2. The training environment uses 3.10.7, which can render the same plotted data slightly differently.

```bash
python scripts/check_results.py results
python paper/plot_figure2.py --results results --output results/figures
```

| Path under the output directory | Contents |
| --- | --- |
| `experiment/config.json`, `experiment/selected_genes.tsv` | Training settings, input fingerprints and the structure-selected panel before the depth filter |
| `experiment/fits/<seed>/<model>/` | Fitted weights for learned models, fit records and evaluation files |
| `experiment/report/test_model_summary.tsv`, `test_by_tissue.tsv`, `test_paired_jsd.tsv` | Main test metrics, tissue-level results and paired comparisons. The same directory contains validation tables and `test_comparison.png` |
| `order_control/permutation_coverage.tsv`, `order_control/report/test_paired_jsd.tsv` | Counts of paths whose order changed and the paired tests against shuffled and unordered models |
| `external_gtex_v9/matched_models.tsv`, `matched_paired_jsd.tsv` | Cross-cohort results for lung, with donor and gene support |
| `external_gtex_v9/all_tissues_unconditional.tsv`, `manifest.json` | Tissue-macro averages for the models without a tissue input and the external support counts (46 donors, 855 genes, 20,736 observations) |

## Inputs and public sources

**ENCODE.** The 157 QC-passing human long-read RNA libraries are Oxford Nanopore PromethION GRCh38 BAMs. The accession table links each public BAM and experiment and records the source MD5. The original quantification used IsoQuant 3.13.1 with the GRCh38 no-alt analysis set and GENCODE v29 primary assembly. The preparation merges identical exon chains within genes, sums reference counts for those aliases and pools libraries within donor and tissue. The prepared matrix contains 165,114 candidate paths from 21,658 genes across 150 donor–tissue units. [Alignment accessions and checksums](../benchmark/encode/alignments.tsv) · [ENCODE reference set](https://www.encodeproject.org/references/ENCSR925QOG/) · [Original v29 GTF](https://www.encodeproject.org/files/gencode.v29.primary_assembly.annotation_UCSC_names/@@download/gencode.v29.primary_assembly.annotation_UCSC_names.gtf.gz)

**GTEx.** The source count matrix from Glinos et al. contains 149,837 transcript rows and 92 library columns. The study kept 66 native bulk libraries after matching anatomical labels and excluding cell cultures and libraries outside the native cDNA panel. Among the 2,828 structurally eligible ENCODE test genes, 1,050 had identical sets of versioned transcript IDs and exon geometry across GENCODE v26/v29 and complete count rows. The bundled external count table covers 4,854 transcripts. [GTEx source study](https://doi.org/10.1038/s41586-022-05035-y) · [Original matrix, annotation and reference URLs with SHA-256](../benchmark/gtex/preparation.json)

| File under `benchmark/` | Data dictionary |
| --- | --- |
| `encode/genes.tsv` | Versioned gene ID, chromosome, split and zero-based half-open range of rows in `candidates.tsv` |
| `encode/candidates.tsv` | One representative transcript ID per distinct exon chain, its gene ID, and all versioned transcript aliases pooled into that row |
| `encode/paths.npz` | Packed event arrays. Candidate row `i` uses slice `offsets[i]:offsets[i+1]`. Types 0/1/2 denote transcript start, splice junction and transcript end. Four geometry columns hold the two relative positions, log1p of the endpoint distance and log1p of the gene span. The loader divides the two log columns by 10 |
| `encode/counts.npz` | SciPy sparse integer matrix, candidate rows × donor–tissue columns ordered as in `units.tsv` |
| `encode/units.tsv`, `encode/samples.tsv` | Pooled analysis units and individual contributing ENCODE file accessions, public donor identifiers, tissue labels and split assignments |
| `encode/manifest.json`, `encode/alignments.tsv` | Original preparation counts and upstream checksums, plus the retained public alignment accession manifest |
| `gtex/counts.tsv.gz`, `gtex/samples.tsv` | Catalogue-matched transcript count table with one column per library, and public sample ID, donor ID and original tissue label for each column |
| `gtex/preparation.json` | Original GTEx/GENCODE resource URLs, recorded source checksums and harmonization counts |

## Rebuild prepared inputs if needed

The standard run uses the bundled processed inputs. For a GTEx preparation audit, download the three resources listed in `benchmark/gtex/preparation.json` into one directory, using the filenames given as JSON keys. Obtain the ENCODE v29 GTF linked above and verify its checksum against `original_reference_sha256`. After running the study, use the frozen gene panel to repeat the v26/v29 comparison, reconstruct the harmonized tables and produce per-gene and per-library audit files.

```bash
python -m isoform_study.prepare_gtex \
    --source downloads/gtex \
    --original-reference downloads/gencode.v29.primary_assembly.annotation_UCSC_names.gtf.gz \
    --selected results/experiment/selected_genes.tsv \
    --output rebuilt/gtex
```

For ENCODE, the starting point for `isoform_study.prepare` is an IsoQuant grouped count matrix, feature and barcode tables, total transcript counts, a QC decision table and the GENCODE reference. If you have these upstream files, arrange them at the relative paths recorded in `benchmark/encode/manifest.json` and run the following command. Raw alignment processing and upstream QC remain separate prerequisites for starting from BAMs.

```bash
python -m isoform_study.prepare --root upstream-study --output rebuilt/encode --seed 17
```
