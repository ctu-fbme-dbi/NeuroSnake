import csv
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_thalamic_validation_bundle import build_bundle  # noqa: E402


def test_bundle_keeps_probabilities_and_omits_raw_maps(tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "thalamic_nuclei_label_manifest.tsv").write_text("manifest\n")
    (reference / "thalamic_nuclei_labels_highres.nii.gz").write_text("large\n")

    convergence = tmp_path / "convergence" / "mrtrix" / "left_ants_competitive"
    convergence.mkdir(parents=True)
    (convergence / "metrics.tsv").write_text("metric\n")

    target = tmp_path / "target_parcellation" / "mrtrix" / "left_ants_competitive"
    (target / "probability").mkdir(parents=True)
    (target / "raw").mkdir()
    (target / "probability" / "motor.nii.gz").write_text("probability\n")
    (target / "raw" / "motor.nii.gz").write_text("raw\n")
    (target / "target_manifest.tsv").write_text("manifest\n")

    underlay = tmp_path / "mean_b0.nii.gz"
    underlay.write_text("underlay\n")
    out = tmp_path / "bundle"
    build_bundle(
        reference_dir=reference,
        convergence_dirs=[convergence],
        target_dirs=[target],
        underlays=[underlay],
        out_dir=out,
        subject="900001",
    )

    with (out / "download_manifest.tsv").open() as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    names = {row["relative_path"] for row in rows}
    assert any("probability/motor.nii.gz" in name for name in names)
    assert not any("/raw/" in name for name in names)
    assert not any("highres" in name for name in names)
    archive = out / "900001_thalamic_validation_bundle.tar.gz"
    with tarfile.open(archive) as handle:
        archived = set(handle.getnames())
    assert "900001/download_manifest.tsv" in archived
    assert (out / ".complete").is_file()
