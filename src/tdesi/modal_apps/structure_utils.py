"""Shared pMHC structure normalization, MSA conversion, and QC helpers."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import gemmi
    import numpy as np

from tdesi.modal_apps.pmhc_defaults import HLA_A0201_HEAVY, HUMAN_B2M


def _needleman_wunsch_indices(canon_seq: str, obs_seq: str) -> list[tuple[int, int]]:
    """Pure-Python/NumPy global sequence alignment returning matched (canon_idx, obs_idx) pairs.

    Zero BioPython dependency so this works cleanly in every minimal Modal container.
    """
    import numpy as np

    n, m = len(canon_seq), len(obs_seq)
    if canon_seq == obs_seq:
        return [(i, i) for i in range(n)]

    match_score = 2
    mismatch_score = -5
    gap_score = -4

    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    tb = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0=diag, 1=up(gap obs), 2=left(gap canon)
    for i in range(1, n + 1):
        dp[i, 0] = i * gap_score
        tb[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = j * gap_score
        tb[0, j] = 2

    for i in range(1, n + 1):
        ci = canon_seq[i - 1]
        for j in range(1, m + 1):
            diag = dp[i - 1, j - 1] + (match_score if ci == obs_seq[j - 1] else mismatch_score)
            up = dp[i - 1, j] + gap_score
            left = dp[i, j - 1] + gap_score
            if diag >= up and diag >= left:
                dp[i, j] = diag
                tb[i, j] = 0
            elif up >= left:
                dp[i, j] = up
                tb[i, j] = 1
            else:
                dp[i, j] = left
                tb[i, j] = 2

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = int(tb[i, j])
        if i > 0 and j > 0 and move == 0:
            if canon_seq[i - 1] == obs_seq[j - 1]:
                pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def _chain_poly_residues(chain: gemmi.Chain) -> tuple[list[gemmi.Residue], str]:
    import gemmi

    poly = chain.get_polymer()
    residues: list[gemmi.Residue] = []
    aas: list[str] = []
    for res in poly:
        if res.find_atom("CA", "*") is None:
            continue
        info = gemmi.find_tabulated_residue(res.name)
        aa = info.one_letter_code.upper() if info.one_letter_code else "X"
        if aa == " ":
            aa = "X"
        residues.append(res)
        aas.append(aa)
    return residues, "".join(aas)


def _clone_residue(res: gemmi.Residue, new_seqid: int) -> gemmi.Residue:
    import gemmi

    out = gemmi.Residue()
    out.name = res.name
    out.seqid = gemmi.SeqId(str(new_seqid))
    out.entity_type = gemmi.EntityType.Polymer
    seen_atoms: set[str] = set()
    for atom in res:
        # Keep primary altloc only
        if atom.name in seen_atoms:
            continue
        if atom.altloc not in ("\x00", " ", "A", ""):
            continue
        seen_atoms.add(atom.name)
        a = atom.clone()
        a.altloc = "\x00"
        out.add_atom(a)
    # Fallback in case first altloc wasn't A
    if len(out) == 0:
        for atom in res:
            if atom.name in seen_atoms:
                continue
            seen_atoms.add(atom.name)
            a = atom.clone()
            a.altloc = "\x00"
            out.add_atom(a)
    return out


def normalize_pmhc_cif_str(
    struct_text: str,
    peptide_seq: str,
    *,
    fmt: str = "mmcif",
    copy_index: int = 0,
    keep_waters: bool = False,
    allow_groove_only: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Normalize any pMHC CIF/PDB string to canonical chains A (Heavy), B (B2M optional), C (Pep).

    Residue numbering is mapped deterministically to 1..len(canon_seq) for each chain.
    """
    import gemmi
    import numpy as np

    if fmt.lower() in ("cif", "mmcif"):
        st = gemmi.cif.read_string(struct_text)
        structure = gemmi.make_structure_from_block(st.sole_block())
    else:
        structure = gemmi.read_pdb_string(struct_text)

    model = structure[0]
    heavy_cands: list[tuple[list[gemmi.Residue], str]] = []
    b2m_cands: list[tuple[list[gemmi.Residue], str]] = []
    pep_cands: list[tuple[list[gemmi.Residue], str]] = []

    for ch in model:
        res, seq = _chain_poly_residues(ch)
        if not res:
            continue
        if len(res) == len(HLA_A0201_HEAVY) + len(peptide_seq) and seq.endswith(peptide_seq):
            heavy_cands.append((res[: len(HLA_A0201_HEAVY)], HLA_A0201_HEAVY))
            pep_cands.append((res[len(HLA_A0201_HEAVY) :], peptide_seq))
            continue
        if len(res) >= 170 and ("GSHSM" in seq or "SHSMR" in seq):
            heavy_cands.append((res, seq))
        elif 90 <= len(res) <= 110 and ("IQRTP" in seq or "QRTPK" in seq):
            b2m_cands.append((res, seq))
        elif len(res) == len(peptide_seq):
            pep_cands.append((res, seq))

    if copy_index >= len(heavy_cands) or copy_index >= len(pep_cands):
        raise ValueError(
            f"Could not locate Heavy+Peptide copy {copy_index}: "
            f"found H={len(heavy_cands)}, B={len(b2m_cands)}, P={len(pep_cands)}"
        )

    h_res, h_seq = heavy_cands[copy_index]
    p_res, p_seq = pep_cands[copy_index]
    b_entry = b2m_cands[copy_index] if copy_index < len(b2m_cands) else None

    out_st = gemmi.Structure()
    out_st.name = "pMHC"
    out_model = gemmi.Model("1")

    is_groove_only = allow_groove_only and len(h_res) <= 185
    heavy_target = HLA_A0201_HEAVY[:180] if is_groove_only else HLA_A0201_HEAVY
    h_pairs = _needleman_wunsch_indices(heavy_target, h_seq)
    ch_a = gemmi.Chain("A")
    for ci, oi in h_pairs:
        ch_a.add_residue(_clone_residue(h_res[oi], ci + 1))
    out_model.add_chain(ch_a)

    has_b2m = b_entry is not None
    b2m_len = 0
    if b_entry is not None:
        b_res, b_seq = b_entry
        b_pairs = _needleman_wunsch_indices(HUMAN_B2M, b_seq)
        ch_b = gemmi.Chain("B")
        for ci, oi in b_pairs:
            ch_b.add_residue(_clone_residue(b_res[oi], ci + 1))
        b2m_len = len(ch_b)
        out_model.add_chain(ch_b)

    p_pairs = _needleman_wunsch_indices(peptide_seq, p_seq)
    if len(p_pairs) != len(peptide_seq):
        p_pairs = [(i, i) for i in range(min(len(peptide_seq), len(p_res)))]
    ch_c = gemmi.Chain("C")
    for ci, oi in p_pairs:
        ch_c.add_residue(_clone_residue(p_res[oi], ci + 1))
    out_model.add_chain(ch_c)

    if keep_waters:
        ch_w = gemmi.Chain("W")
        w_idx = 1
        for ch in model:
            for r in ch:
                if r.name in ("HOH", "WAT"):
                    rw = gemmi.Residue()
                    rw.name = "HOH"
                    rw.seqid = gemmi.SeqId(str(w_idx))
                    rw.entity_type = gemmi.EntityType.Water
                    for atom in r:
                        rw.add_atom(atom.clone())
                    ch_w.add_residue(rw)
                    w_idx += 1
        if len(ch_w) > 0:
            out_model.add_chain(ch_w)

    out_st.add_model(out_model)
    out_st.setup_entities()
    for ent in out_st.entities:
        ent.subchains = [s for s in ent.subchains]

    b_vals_c = [
        r.find_atom("CA", "*").b_iso
        for r in out_model["C"]
        if r.find_atom("CA", "*") is not None
    ]
    b_vals_all = [
        r.find_atom("CA", "*").b_iso
        for ch in out_model
        if ch.name in ("A", "B", "C")
        for r in ch
        if r.find_atom("CA", "*") is not None
    ]
    # Auto-detect 0..1 vs 0..100 pLDDT scale
    pep_plddt = float(np.mean(b_vals_c)) if b_vals_c else float("nan")
    all_plddt = float(np.mean(b_vals_all)) if b_vals_all else float("nan")
    if math.isfinite(all_plddt) and all_plddt <= 1.5:
        pep_plddt *= 100.0
        all_plddt *= 100.0

    doc = out_st.make_mmcif_document()
    info = {
        "heavy_len": len(ch_a),
        "has_b2m": has_b2m,
        "b2m_len": b2m_len,
        "peptide_len": len(ch_c),
        "ca_bfactor_pep": round(pep_plddt, 3) if math.isfinite(pep_plddt) else None,
        "ca_bfactor_all": round(all_plddt, 3) if math.isfinite(all_plddt) else None,
    }
    return doc.as_string(), info


def parse_a3m_records(a3m_text: str) -> list[tuple[str, str]]:
    """Parse an A3M string into list of (header, sequence)."""
    records: list[tuple[str, str]] = []
    hdr: str | None = None
    seq_parts: list[str] = []
    for raw_line in a3m_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            continue
        if line.startswith(">"):
            if hdr is not None:
                records.append((hdr, "".join(seq_parts)))
            hdr = line[1:].strip()
            seq_parts = []
        else:
            seq_parts.append(line)
    if hdr is not None:
        records.append((hdr, "".join(seq_parts)))
    return records


def a3m_to_aligned_a3m_slice(a3m_text: str, prefix_len: int = 180) -> tuple[str, int]:
    """Slice an A3M file onto the first `prefix_len` match columns (stripping insertions).

    Produces clean fixed-width aligned sequences suitable for MHC-Fine (`180`-aa groove).
    """
    records = parse_a3m_records(a3m_text)
    if not records:
        raise ValueError("Empty A3M input")

    query_seq = records[0][1]
    if len(query_seq) < prefix_len:
        raise ValueError(f"Query sequence too short: {len(query_seq)} < {prefix_len}")

    lines: list[str] = []
    seen_seqs: set[str] = set()
    kept = 0
    for idx, (hdr, seq) in enumerate(records):
        # Match columns correspond to uppercase letters or '-' (lowercase = insertions)
        match_cols = "".join(ch for ch in seq if not ch.islower())
        if len(match_cols) < prefix_len:
            continue
        sliced = match_cols[:prefix_len]
        # Skip hits that are pure gaps across the groove domain
        if idx > 0 and sliced.count("-") >= prefix_len - 20:
            continue
        if idx > 0 and sliced in seen_seqs:
            continue
        seen_seqs.add(sliced)
        lines.append(f">{hdr}")
        lines.append(sliced)
        kept += 1
    return "\n".join(lines) + "\n", kept


def subsample_a3m_records(
    paired_a3m: str,
    unpaired_a3m: str,
    *,
    seed: int,
    max_paired: int = 256,
    max_unpaired: int = 512,
    shared_paired_indices: np.ndarray | None = None,
) -> tuple[str, str, np.ndarray]:
    """Deterministically subsample paired and unpaired A3M rows while keeping query row 0."""
    p_recs = parse_a3m_records(paired_a3m)
    u_recs = parse_a3m_records(unpaired_a3m)
    import numpy as np

    rng = np.random.default_rng(seed)

    if shared_paired_indices is None:
        n_p = max(0, len(p_recs) - 1)
        k_p = min(max_paired, n_p)
        shared_paired_indices = (
            np.sort(rng.choice(np.arange(1, len(p_recs)), size=k_p, replace=False))
            if k_p > 0
            else np.array([], dtype=int)
        )

    sub_p = [p_recs[0]] + [p_recs[int(i)] for i in shared_paired_indices if int(i) < len(p_recs)]

    n_u = max(0, len(u_recs) - 1)
    k_u = min(max_unpaired, n_u)
    u_idx = (
        np.sort(rng.choice(np.arange(1, len(u_recs)), size=k_u, replace=False))
        if k_u > 0
        else np.array([], dtype=int)
    )
    sub_u = [u_recs[0]] + [u_recs[int(i)] for i in u_idx]

    p_txt = "".join(f">{h}\n{s}\n" for h, s in sub_p)
    u_txt = "".join(f">{h}\n{s}\n" for h, s in sub_u)
    return p_txt, u_txt, shared_paired_indices


def a3m_to_boltz_csv(
    paired_a3m: str,
    unpaired_a3m: str,
    *,
    max_total: int = 8192,
) -> tuple[str, dict[str, int]]:
    """Convert paired + unpaired A3M files to Boltz-2 CSV format (`key,sequence`).

    Row 0 is query (key=0), paired hits carry matching keys 1..N_paired, and
    unpaired hits carry key=-1. A3M lowercase insertions and '-' gaps are kept
    intact because Boltz's `parse_csv` counts lowercase deletions identically to A3M.
    """
    p_recs = parse_a3m_records(paired_a3m)
    u_recs = parse_a3m_records(unpaired_a3m)
    if not p_recs and not u_recs:
        raise ValueError("Both paired and unpaired A3Ms are empty")

    rows: list[tuple[int, str]] = []
    seen_ungapped: set[str] = set()

    # Query sequence (key=0)
    q_seq = (p_recs[0][1] if p_recs else u_recs[0][1]).strip()
    rows.append((0, q_seq))
    seen_ungapped.add(q_seq.replace("-", "").upper())

    n_paired_added = 0
    for idx, (_, seq) in enumerate(p_recs[1:], start=1):
        s = seq.strip()
        if not s:
            continue
        ungapped = s.replace("-", "").upper()
        if ungapped in seen_ungapped:
            continue
        seen_ungapped.add(ungapped)
        rows.append((idx, s))
        n_paired_added += 1
        if len(rows) >= max_total:
            break

    n_unpaired_added = 0
    for _, seq in u_recs[1:]:
        if len(rows) >= max_total:
            break
        s = seq.strip()
        if not s:
            continue
        ungapped = s.replace("-", "").upper()
        if ungapped in seen_ungapped:
            continue
        seen_ungapped.add(ungapped)
        rows.append((-1, s))
        n_unpaired_added += 1

    csv_lines = ["key,sequence"] + [f"{k},{s}" for k, s in rows]
    stats = {
        "total_rows": len(rows),
        "paired_rows": n_paired_added,
        "unpaired_rows": n_unpaired_added,
    }
    return "\n".join(csv_lines) + "\n", stats

