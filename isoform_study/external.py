"""Evaluate frozen models on an external, catalogue-complete transcript count matrix.

The count TSV has gene_id, transcript_id (versioned), and one integer raw-count
column per library. It must include the full quantified target set for each gene
considered, including explicit zeros. The sample TSV has sample_id, donor_id,
and tissue. Use a distinct descriptive label for each unmatched tissue.
"""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from . import report
from . import order_control
from .model import IsoformModel
from .train import Data, digest, evaluate


SEEDS = (17, 29, 43)
UNCONDITIONAL = ('uniform', 'gru_no_tissue')


def read_counts(path, sample_ids, gene_keys):
    """Read only relevant genes while allowing large external reference inventories."""
    kept = []
    for frame in pd.read_csv(path, sep='\t', usecols=['gene_id', 'transcript_id', *sample_ids],
                             dtype={'gene_id': str, 'transcript_id': str}, chunksize=8192):
        if frame[['gene_id', 'transcript_id']].isna().any().any():
            raise ValueError('Missing gene or transcript ID in the count matrix')
        frame['gene_key'] = frame.gene_id.str.split('.', n=1, regex=False).str[0]
        kept.append(frame.loc[frame.gene_key.isin(gene_keys)])
    selected = pd.concat(kept, ignore_index=True)
    if selected.transcript_id.duplicated().any():
        raise ValueError('Duplicate transcript ID in the external panel')
    counts = selected[sample_ids].to_numpy(dtype=np.float64)
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError('External reference counts must be finite nonnegative integers')
    return selected


def match_catalogue(genes, candidates, external):
    groups = external.groupby('gene_key').transcript_id.agg(set).to_dict()
    matches, audit = [], []
    for gene in genes.itertuples(index=False):
        reference = set(candidates.iloc[gene.start:gene.stop].aliases.str.split(',').explode())
        offered = groups.get(gene.gene_id.split('.')[0], set())
        missing, extra = reference - offered, offered - reference
        match = not missing and not extra
        matches.append(match)
        audit.append((gene.gene_id, gene.chromosome, len(reference), len(offered),
                      len(missing), len(extra), match))
    columns = ['gene_id', 'chromosome', 'reference_transcripts', 'external_transcripts',
               'missing_transcripts', 'extra_transcripts', 'catalogue_match']
    return genes.loc[matches].copy(), pd.DataFrame(audit, columns=columns)


def pool_counts(candidates, external, samples):
    # Map aliases to the exact frozen candidate row, and sum technical libraries
    # into donor × tissue units before applying the original depth threshold.
    mapping = candidates.aliases.str.split(',').explode().reset_index()
    rows = external.transcript_id.map(mapping.set_index('aliases')['index'])
    keep = rows.notna()
    rows = rows[keep].to_numpy(dtype=int)
    units = samples[['donor_id', 'tissue']].drop_duplicates().reset_index(drop=True)
    library_unit = pd.MultiIndex.from_frame(units).get_indexer(
        pd.MultiIndex.from_frame(samples[['donor_id', 'tissue']]))
    library_counts = sparse.csr_matrix(external.loc[keep, samples.sample_id.tolist()].to_numpy(dtype=np.int64))
    collapse_alias = sparse.csr_matrix((np.ones(len(rows), dtype=np.int64), (rows, np.arange(len(rows)))),
                                       shape=(len(candidates), len(rows)))
    collapse_library = sparse.csr_matrix((np.ones(len(samples), dtype=np.int64),
                                          (np.arange(len(samples)), library_unit)),
                                         shape=(len(samples), len(units)))
    return (collapse_alias @ library_counts @ collapse_library).tocsr(), units


class ExternalData(Data):
    """Adapt the external counts to the original batching and model inputs."""

    def __init__(self, prepared, genes, candidates, external, samples, training_tissues, min_depth):
        self.counts, self.units = pool_counts(candidates, external, samples)
        self.tissues = training_tissues + sorted(set(self.units.tissue) - set(training_tissues))
        self.names = candidates.transcript_id.to_numpy()
        with np.load(prepared / 'paths.npz', allow_pickle=False) as geometry:
            self.features = geometry['features'].astype(np.float32)
            self.features[:, 2:] /= 10  # Same fixed scale used by train.Data.
            self.types = geometry['types'].astype(np.int64)
            self.offsets = geometry['offsets'].astype(np.int64)
        self.lengths = np.diff(self.offsets)
        genes['longest'] = [self.lengths[g.start:g.stop].max() for g in genes.itertuples(index=False)]
        by_tissue = {self.tissues.index(label): indices.to_numpy()
                     for label, indices in self.units.groupby('tissue').groups.items()}
        all_cells = self._cells(genes, by_tissue, min_depth)
        self.cells = {'all': all_cells, 'matched': [c for c in all_cells if c.tissue < len(training_tissues)]}


def save_table(frame, path):
    frame.to_csv(path, sep='\t', index=False, float_format='%.10g')


def check_weights(args, matched_labels):
    models = list(report.MODELS if matched_labels else UNCONDITIONAL)
    if args.order_control and matched_labels:
        control = json.loads((args.order_control / 'config.json').read_text())
        if (control['original_config_sha256'] != digest(args.experiment / 'config.json')
                or control['implementation_sha256'] != digest(Path(order_control.__file__))
                or control['seeds'] != list(SEEDS)):
            raise ValueError('Shuffle control differs from the frozen experiment, code or seed panel')
        models.append(order_control.CONTROL)
    paths = {}
    for model in models:
        if model == 'uniform':
            continue
        directory = args.order_control if model == order_control.CONTROL else args.experiment
        for seed in SEEDS:
            path = directory / 'fits' / str(seed) / model / 'weights.pt'
            if not path.is_file():
                raise FileNotFoundError(f'Missing frozen weights for {model}, seed {seed}: {path}')
            paths[model, seed] = path
    return models, paths


def run(args, out):
    config = json.loads((args.experiment / 'config.json').read_text())
    for filename, expected in config['code_sha256'].items():
        if digest(Path(__file__).with_name(filename)) != expected:
            raise ValueError(f'Frozen training code checksum differs for {filename}')
    for filename in ('genes.tsv', 'candidates.tsv', 'units.tsv', 'paths.npz'):
        if digest(args.prepared / filename) != config['data_sha256'][filename]:
            raise ValueError(f'Frozen data checksum differs for {filename}')
    args.batch_size, args.token_budget = config['batch_size'], config['token_budget']
    internal = pd.read_csv(args.prepared / 'units.tsv', sep='\t')
    training_tissues = sorted(set(internal.loc[internal.split == 'train', 'tissue']))
    samples = pd.read_csv(args.samples, sep='\t', dtype=str)[['sample_id', 'donor_id', 'tissue']]
    if samples.empty or samples.isna().any().any() or samples.sample_id.duplicated().any():
        raise ValueError('Invalid external sample metadata')
    if set(samples.sample_id) & set(internal.sample_ids.str.split(',').explode()) or set(samples.donor_id) & set(internal.donor_id):
        raise ValueError('External identifiers overlap the original cohort')
    models, paths = check_weights(args, set(samples.tissue) & set(training_tissues))
    weights = {f'{seed}/{model}': digest(path) for (model, seed), path in paths.items()}
    genes = pd.read_csv(args.prepared / 'genes.tsv', sep='\t')
    locked = pd.read_csv(args.experiment / 'selected_genes.tsv', sep='\t')
    eligible = genes[genes.gene_id.isin(locked.loc[locked.split == 'test', 'gene_id'])]
    if not eligible.chromosome.isin(['chr19', 'chr20', 'chr21', 'chr22']).all():
        raise ValueError('Unexpected chromosome among locked test genes')
    candidates = pd.read_csv(args.prepared / 'candidates.tsv', sep='\t')
    external = read_counts(args.counts, samples.sample_id.tolist(), set(eligible.gene_id.str.split('.').str[0]))
    eligible, audit = match_catalogue(eligible, candidates, external)
    save_table(audit, out / 'catalogue_audit.tsv')
    data = ExternalData(args.prepared, eligible, candidates, external, samples, training_tissues, config['min_depth'])
    if not data.cells['all']:
        raise ValueError('No external gene units pass catalogue and depth requirements')
    save_table(data.units, out / 'units.tsv')
    records = []
    for name in models:
        panel = 'all' if name in UNCONDITIONAL else 'matched'
        if not data.cells[panel]:
            continue
        architecture = name
        if name == order_control.CONTROL:
            architecture = 'gru'
            # This is the final model. All preceding evaluations used the natural order.
            order_control.shuffle_junctions(data.features, data.types, data.offsets, data.names)
        for seed in SEEDS:
            model = None
            if name != 'uniform':
                path = paths[name, seed]
                model = IsoformModel(architecture, len(training_tissues))
                model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                evaluate(data, panel, name, model, seed, args, Path(tmp))
                records.append(pd.read_csv(Path(tmp) / f'{panel}_metrics.tsv.gz', sep='\t'))
    groups = pd.concat(records, ignore_index=True)
    save_table(groups, out / 'metrics.tsv.gz')
    matched = groups[groups.tissue.isin(training_tissues)]
    if not matched.empty:
        for filename, table in zip(('matched_models', 'matched_seeds', 'matched_tissues'), report.performance_tables(matched, models=models)):
            save_table(table, out / f'{filename}.tsv')
        save_table(report.paired_jsd(matched, 2000, 20261201, models=models), out / 'matched_paired_jsd.tsv')
    free = groups[groups.model.isin(UNCONDITIONAL)]
    by_unit = free.groupby([*report.RUN, *report.UNIT])[report.METRICS].mean()
    by_seed = by_unit.groupby([*report.RUN, 'tissue']).mean().groupby(report.RUN).mean()
    save_table(by_seed.groupby('model').mean().reset_index(), out / 'all_tissues_unconditional.tsv')
    counts = {}
    for label, panel in [('all', free), ('matched', matched)]:
        support = panel[['gene_id', 'tissue', 'donor_id']].drop_duplicates()
        counts[label] = dict(genes=support.gene_id.nunique(), donors=support.donor_id.nunique(),
                             tissues=support.tissue.nunique(), groups=len(support))
    manifest = dict(inputs={str(p): digest(p) for p in (args.counts, args.samples, args.experiment / 'config.json',
                                                        args.experiment / 'selected_genes.tsv')},
                    checkpoints_sha256=weights, structurally_eligible_genes=len(audit),
                    catalogue_matched_genes=len(eligible), min_depth=config['min_depth'], seeds=SEEDS,
                    libraries=len(samples), units=len(data.units), support=counts, training_tissues=training_tissues)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print(json.dumps(counts))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--counts', type=Path, required=True)
    p.add_argument('--samples', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepared', type=Path, default=Path('results/prepared'))
    p.add_argument('--experiment', type=Path, default=Path('results/experiment'))
    p.add_argument('--order-control', type=Path, help='Optional frozen same-GRU internal-junction shuffle fits')
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        p.error(f'Output already exists: {args.output}')
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp) / 'evaluation'
        out.mkdir()
        run(args, out)
        out.rename(args.output)


if __name__ == '__main__':
    main()
