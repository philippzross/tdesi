# Python Tutorial

`tdesi` exposes a lightweight, zero-dependency Python API for working with the
bundled TCRAFT germline reference panel, assembling full-length paired αβ TCRs,
exporting/validating design tables, and inspecting design manifests.

## 1. Load the Bundled TCRAFT Germline Panel

```python
import tdesi

ref = tdesi.load_reference()
print(f"tdesi v{tdesi.__version__}")
print(f"TRAV={len(ref.trav)}, TRAJ={len(ref.traj)}, TRBV={len(ref.trbv)}, TRBJ={len(ref.trbj)}")
print(f"CDR3 length bounds: {ref.cdr3_min_length}-{ref.cdr3_max_length} aa")
```

To point at a custom reference directory without changing code, set
`TDESI_REF_DIR=/path/to/reference` or pass `tdesi.load_reference(Path(...))`.

## 2. Assemble a Paired αβ TCR

`assemble_tcr` stitches the exact TCRAFT V-gene framework, CDR3 loop (verifying
the conserved `C` and `F`/`W` anchors), J-gene post-anchor framework, and
constant domain (`TRAC` / `TRBC`):

```python
from tdesi import assemble_tcr

tcr = assemble_tcr(
    v_alpha="TRAV12-2",
    cdr3_alpha="CAVNVAGKSTF",
    j_alpha="TRAJ27",
    v_beta="TRBV6-5",
    cdr3_beta="CASSYVGNTGELFF",
    j_beta="TRBJ2-2",
)

print("Alpha full length:", len(tcr.alpha_full))
print("Beta full length:", len(tcr.beta_full))
```

## 3. Build, Write, and Validate a Design CSV

```python
from pathlib import Path
from tdesi import (
    DesignCandidate,
    build_design_rows,
    validate_design_csv,
    write_design_csv,
)

candidates = [
    DesignCandidate(
        epitope="SLLMWITQC",
        v_alpha="TRAV12-2",
        cdr3_alpha="CAVNVAGKSTF",
        j_alpha="TRAJ27",
        v_beta="TRBV6-5",
        cdr3_beta="CASSYVGNTGELFF",
        j_beta="TRBJ2-2",
        rank=1,
    ),
]

rows = build_design_rows(candidates, prefix="nyeso", auto_rank=True)
out_csv = write_design_csv(rows, Path("nyeso_designs.csv"))

report = validate_design_csv(out_csv, expected_prefix="nyeso")
print(report.format_text())
assert report.is_valid
```

## 4. Load and Inspect a Target Manifest

```python
from pathlib import Path
from tdesi.pipelines.schemas import load_design_manifest

manifest = load_design_manifest(Path("nyeso_manifest.json"))
for target_id, target in manifest.targets.items():
    print(target_id, target.peptide, len(target.positive_design_conformers))
```

## Public API Summary

Top-level symbols exported lazily from `tdesi`:

- `load_reference`, `default_reference_dir`, `reference_with_targets`, `TCRReference`, `TargetEpitope`
- `assemble_alpha`, `assemble_beta`, `assemble_tcr`, `AssembledTCR`
- `DesignCandidate`, `build_design_rows`, `read_candidates_csv`, `write_design_csv`
- `ValidationIssue`, `ValidationReport`, `validate_design_rows`, `validate_design_csv`
- `CANONICAL_AMINO_ACIDS`, `DESIGN_COLUMNS`, `__version__`
