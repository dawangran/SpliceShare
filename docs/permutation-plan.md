# Sensitivity to the junction permutation map

The original same-architecture comparison used a single transcript-specific permutation map. It was designed after inspection of the initial architecture comparison. The revision retains that comparison and adds three maps. The following choices were fixed before fitting the additional shuffled models.

| Map | String prepended to the representative transcript ID |
| --- | --- |
| original | `isoform-junction-shuffle-v1/` |
| map01 | `isoform-junction-shuffle-revision-v1/map01/` |
| map02 | `isoform-junction-shuffle-revision-v1/map02/` |
| map03 | `isoform-junction-shuffle-revision-v1/map03/` |

For each transcript, SHA-256 of the UTF-8 string seeds NumPy PCG64 (big-endian unsigned integer). A uniformly sampled permutation reorders complete internal junction rows. Transcripts with zero or one junction have only one possible order. Identity draws on longer transcripts are retained. The start and end rows, lengths, numerical features, candidate sets, count targets and splits are identical across maps.

Each additional shuffled GRU is fitted from scratch at each of the original seeds 17, 29 and 43. At a given seed the ordered and all shuffled fits share the initial weights, the epoch-specific group samples and the batch order. The same transcript-specific map is used for training, internal evaluation and external inference; GTEx data supply no fit targets. The ordered models are reused. Report every combination in ENCODE test and matched GTEx lung. The endpoint is ordered minus shuffled mean Jensen–Shannon divergence (JSD), using the paper's gene-within-donor/tissue, donor-within-tissue, tissue and then seed weighting. Summarize the three new map means and their range separately from the original. Their range is descriptive; the primary gene-and-donor resampling interval remains conditional on the original map.
