# Interpreting Scores & Scientific Caveats

> **Important:** Every score produced by `tdesi` (`LL`, `iPAE`, `ipTM`,
> `delta_decoy_ipae`, `delta_decoy_pair_iptm`, `final_score`, and structural
> priors) is a **computational proxy**, not a measured binding affinity ($K_D$),
> T-cell activation assay, or off-target safety screen. Wet-lab experimental
> validation (e.g., SPR/BLI, tetramer staining, or cellular activation) is
> required before drawing functional or therapeutic conclusions.

## Stage-by-Stage Metric Summary

| Stage | Key Columns / Gates | Direction | Meaning |
| :--- | :--- | :---: | :--- |
| **Stage 1** Dock Atlas | `crossing_angle_deg`, `incident_angle_deg`, `pep_contact_fraction`, `canonical_polarity` | Gate | Ensures germline TCR templates adopt canonical diagonal docking geometry over the pMHC groove (`25°–85°` crossing, `≤25°` incident, `≥25%` peptide contact). |
| **Stage 2** Contrastive Inverse Folding | `contrastive_score`, `ll_target`, `ll_wt`, `ll_mhc`, `olga_pgen` | Higher is better | Margin-anchored log-likelihood favoring the target pMHC while penalizing WT/self-control (`lambda_wt`) and peptide-free MHC (`lambda_mhc`), regularized by human repertoire generation probability (`OLGA P_gen`). |
| **Stage 3** Co-Folding Screen | `ipae` (lower is better), `iptm` / `pair_iptm` (higher is better), `delta_wt_*`, `delta_decoy_ipae`, `delta_decoy_pair_iptm` | Context-dependent | Predicted interface confidence on the target pMHC and predicted specificity margin over WT controls and unrelated HLA-A\*02:01 decoys (`3REW`, `7ZUC`) across Boltz-2 (`x-ray`, `md`) and Protenix-MSA. |
| **Stage 4** Consensus Ranking | `final_score`, `rank` | Higher `final_score` / lower `rank` | Multi-engine consensus rank with diversity caps (`--max-per-scaffold`, `--max-per-v-pair`) and TCRAFT developability checks. |

## TCRAFT Validation & Developability Checks

`tdesi validate` enforces hard structural/assembly rules (errors) and surfaces
advisory developability warnings:

- **Hard errors:** Unknown TCRAFT V/J gene names, CDR3 length outside `10–18`
  aa, missing conserved `C` / `F` (or `W` for `TRAJ33`, `TRAJ38`, `TRAJ55`)
  anchors, non-canonical amino acids, duplicate designs, or mismatch between
  assembled sequence and TCRAFT germline stitching.
- **Advisory warnings:** Unpaired cysteines in CDR3, N-linked glycosylation
  motifs (`N-X-S/T`), long homopolymers, or extreme net charge/hydrophobicity.
  Pass `--strict-warnings` to treat warnings as non-zero exit failures.

## Adapting Beyond HLA-A\*02:01 9-mers

Default structural priors (groove residue ranges, HLA Arg65 contacts, TCR
center-of-mass gates, canonical crossing-angle bounds), default unrelated decoys
(`3REW` / `CLGGLLTMV`, `7ZUC` / `LLLGIGILV`), and STCRDab dock-atlas defaults
are tuned for **HLA-A\*02:01 9-mer** pMHC complexes. When targeting other HLA
alleles or 8-/10-/11-mer peptides:

1. Replace `unrelated_decoys` in your target manifest JSON with allele- and
   length-matched self-peptides.
2. Supply allele-matched TCR–pMHC crystal templates via `--offline-pdb-dir` and
   `--offline-metadata` if STCRDab coverage for your allele is sparse.
3. Inspect and tune `geometry_gates` in your manifest before running Stage 4
   consensus ranking.
