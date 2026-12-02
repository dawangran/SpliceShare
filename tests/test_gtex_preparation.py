import gzip

import pandas as pd

from isoform_study.prepare_gtex import COUNTS, METADATA, REFERENCE, prepare, sample_panel


def test_library_selection_and_unambiguous_specimen_fallback():
    table = pd.DataFrame({"SAMPID": ["GTEX-D1-1-SM-X", "GTEX-D2-1-SM-X", "GTEX-D2-1-SM-Y",
                                     "GTEX-D3-1-SM-X"],
                          "SMTSD": ["Lung", "Lung", "Liver", "Cells - Cultured fibroblasts"]})
    audit = sample_panel(["GTEX-D1-1-SM-Z_rep2", "GTEX-D2-1-SM-Z", "GTEX-D3-1-SM-X",
                          "GTEX-D1-1-SM-X_direct"], table)
    assert audit.status.tolist() == ["included", "unresolved_tissue", "cell_culture", "outside_native_cdna_panel"]
    assert audit.iloc[0].tissue_match == "specimen"
    assert audit.iloc[0].tissue == "lung"


def test_exact_catalogue_geometry_and_unobserved_transcripts(tmp_path):
    def write_reference(path, version):
        with gzip.open(path, "wt") as handle:
            for gene in ("A", "B", "C"):
                for i in (1, 2):
                    end = 21 if gene == "B" and version == 29 and i == 2 else 20
                    handle.write(f'chr19\tx\texon\t{i}\t{end}\t.\t+\t.\tgene_id "{gene}.1"; transcript_id "{gene}{i}.1";\n')
    write_reference(tmp_path / REFERENCE, 26)
    original = tmp_path / "v29.gtf.gz"
    write_reference(original, 29)
    library = "GTEX-D1-1-SM-X"
    pd.DataFrame({"transcript": ["A1.1", "A2.1", "B1.1", "B2.1", "C1.1"], library: [0, 40, 10, 10, 20]}
                 ).to_csv(tmp_path / COUNTS, index=False, sep="\t")
    pd.DataFrame({"SAMPID": [library], "SMTSD": ["Lung"]}).to_csv(tmp_path / METADATA, index=False, sep="\t")
    locked = tmp_path / "selected.tsv"
    pd.DataFrame({"gene_id": ["A.1", "B.1", "C.1"], "split": ["test"] * 3}).to_csv(locked, index=False, sep="\t")
    dest = tmp_path / "output"
    dest.mkdir()
    prepare(tmp_path, locked, original, dest)
    audit = pd.read_csv(dest / "reference_audit.tsv", sep="\t", index_col="gene_id")
    assert audit.index[audit.eligible].tolist() == ["A"]
    assert audit.loc["B", "shared_ids_with_different_geometry"] == 1
    assert audit.loc["C", "v26_ids_absent_from_counts"] == 1
    assert pd.read_csv(dest / "counts.tsv.gz", sep="\t")[library].tolist() == [0, 40]
