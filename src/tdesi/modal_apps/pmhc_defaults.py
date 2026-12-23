"""Canonical pMHC defaults, Modal pricing constants, and custom peptide target parsing."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from tdesi.reference import CANONICAL_AMINO_ACIDS

# Canonical mature ectodomain of HLA-A*02:01 heavy chain (275 aa, residues 1-275).
HLA_A0201_HEAVY = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYW"
    "DGETRKVKAHSQTHRVDLGTLRGYYNQSEAGSHTVQRMYGCDVGSDWRFLRGYHQYAYDG"
    "KDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLRAYLEGTCVEWLRRYLENGKETLQ"
    "RTDAPKTHMTHHAVSDHEATLRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPAGDGT"
    "FQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWE"
)

# Canonical mature human beta-2-microglobulin (B2M, 99 aa, residues 1-99).
HUMAN_B2M = (
    "IQRTPKIQVYSRHPAENGKSNFLNCYVSGFHPSDIEVDLLKNGERIEKVEHSDLSFSKDW"
    "SFYLLYYTEFTPTEKDEYACRVNHVTLSQPKIVKWDRDM"
)

# Modal public per-second compute rates (reference estimates, modal.com/pricing).
MODAL_GPU_RATE_PER_SEC: dict[str, float] = {
    "T4": 0.000164,
    "L4": 0.000222,
    "A10G": 0.000306,
    "L40S": 0.000542,
    "A100-40GB": 0.000583,
    "A100-80GB": 0.000694,
    "H100": 0.001097,
}
MODAL_CPU_CORE_RATE_PER_SEC = 0.0000131
MODAL_MEM_GIB_RATE_PER_SEC = 0.00000222

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def _validate_target_dict(item: dict[str, Any]) -> dict[str, Any]:
    tid = str(item.get("id", "")).strip()
    pep = str(item.get("peptide", "")).strip().upper()
    if not tid or not _SAFE_ID_RE.fullmatch(tid):
        raise ValueError(
            f"Invalid target id {tid!r}; use letters, digits, underscores, dots, or hyphens."
        )
    if not pep or not (set(pep) <= CANONICAL_AMINO_ACIDS):
        raise ValueError(
            f"Invalid peptide sequence {pep!r} for target {tid!r}; "
            "must contain only canonical 20 amino acids."
        )
    out = dict(item)
    out["id"] = tid
    out["peptide"] = pep
    return out


def parse_peptide_targets(
    peptides: str = "",
    *,
    targets_json: str = "",
) -> list[dict[str, Any]]:
    """Parse user-supplied peptide target specs for Stage 0 pMHC folding.

    Accepts either:
      - ``peptides``: comma-separated ``ID:PEPTIDE`` pairs (or bare ``PEPTIDE``, where the
        peptide itself is used as ``id``), e.g. ``"NYESO:SLLMWITQC,NYESO_WT:SLLMWITQA"``.
      - ``targets_json``: path to a JSON file containing a list of ``{"id", "peptide"}`` dicts.
    """
    specs: list[dict[str, Any]] = []
    if targets_json.strip():
        raw = json.loads(Path(targets_json).read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"{targets_json} must contain a non-empty JSON list of target dicts.")
        for entry in raw:
            if not isinstance(entry, dict):
                raise ValueError(f"Each entry in {targets_json} must be a JSON object.")
            specs.append(_validate_target_dict(entry))

    if peptides.strip():
        for raw_tok in peptides.split(","):
            tok = raw_tok.strip()
            if not tok:
                continue
            if ":" in tok:
                tid, pep = tok.split(":", 1)
                specs.append(_validate_target_dict({"id": tid.strip(), "peptide": pep.strip()}))
            else:
                pep = tok.upper()
                specs.append(_validate_target_dict({"id": pep, "peptide": pep}))

    if not specs:
        raise ValueError(
            "Provide at least one target via --peptides 'ID:PEPTIDE,...' or --targets-json <file>."
        )

    seen_ids: set[str] = set()
    for s in specs:
        if s["id"] in seen_ids:
            raise ValueError(f"Duplicate target id {s['id']!r} in peptide target list.")
        seen_ids.add(s["id"])
    return specs
