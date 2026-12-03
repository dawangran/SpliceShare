# Sensitivity to the junction permutation map

The choices recorded before the nine additional fits are available in the [analysis plan](permutation-plan.md).

The original same-architecture comparison used a single transcript-specific permutation map. It was designed after inspection of the initial architecture comparison. The revision retains that comparison and adds three maps. The original ENCODE and GTEx results were already known. The following choices were fixed before fitting the additional shuffled models.

| Map | String prepended to the representative transcript ID |
| --- | --- |
| original | `isoform-junction-shuffle-v1/` |
| map01 | `isoform-junction-shuffle-revision-v1/map01/` |
| map02 | `isoform-junction-shuffle-revision-v1/map02/` |
| map03 | `isoform-junction-shuffle-revision-v1/map03/` |

For each transcript, SHA-256 of the UTF-8 string seeds NumPy PCG64 (big-endian unsigned integer). A uniformly sampled permutation reorders complete internal junction rows. Transcripts with zero or one junction have only one possible order. Identity draws on longer transcripts are retained. The start and end rows, lengths, numerical features, candidate sets, count targets and splits are identical across maps.

Each additional shuffled GRU is fitted from scratch at each of the original seeds 17, 29 and 43. At a given seed the ordered and all shuffled fits share the initial weights, the epoch-specific group samples and the batch order. The same transcript-specific map is used for training, internal evaluation and external inference; GTEx data supply no fit targets. The ordered models are reused. Report every combination in ENCODE test and matched GTEx lung. The endpoint is ordered minus shuffled mean Jensen–Shannon divergence (JSD), using the paper's gene-within-donor/tissue, donor-within-tissue, tissue and then seed weighting. Summarize the three new map means and their range separately from the original. Their range is descriptive; the primary gene-and-donor resampling interval remains conditional on the original map.

## Results

| Permutation map | ENCODE test ΔJSD | GTEx adult lung ΔJSD |
| --- | ---: | ---: |
| Original | −0.00925 | −0.00827 |
| map01 | −0.00917 | −0.00942 |
| map02 | −0.00855 | −0.00818 |
| map03 | −0.00940 | −0.00808 |
| Mean of three additional maps | −0.00904 | −0.00856 |

In each panel, all nine new map–seed pairs favoured the ordered GRU. The ENCODE and GTEx lung panels retained 26,339 and 2,887 donor–tissue–gene observations respectively across all fits. All contrasts share the same ordered predictions and test data. [Map means and support](../paper/permutation_by_map.tsv) · [All paired seed scores](../paper/permutation_by_seed.tsv) · [ENCODE path coverage](../paper/permutation_coverage.tsv)

## Reproduce the sensitivity analysis

First run the [original benchmark](reproduction.md). From the same repository root and environment, fit each additional map, summarize all results and export the exact input orders.

```bash
for map in map01 map02 map03; do
    python -m isoform_study.permutation_sensitivity --map "$map"
done
python -m isoform_study.permutation_summary
python -m isoform_study.permutation_summary --export-orders
```

Pass `--results DIR` to both programs if the original benchmark is outside `results/`, and `--output DIR` to place or find the new maps outside `results/revision_maps/`. Each map directory contains the per-observation evaluation tables, three new shuffled checkpoints, permutation coverage by split and a manifest of frozen external checkpoint hashes. The summary checks paired evaluation units and depths and verifies that the ordered external scores agree across all four maps. The scores table contains 24 rows (four maps × three seeds × two panels).

The order export needs only the candidate table and packed paths in `benchmark/encode/`. Its 165,114 rows cover the complete prepared candidate catalogue before the modelling filters. Each column contains zero-based indices into the original list of internal junctions for that transcript. A blank cell means zero junctions. For example, `2,0,1` puts the third internal junction first, followed by the first and second. Transcript ends remain fixed. [Exact orders for all four maps](../paper/permutation_orders.tsv.gz)
