"""OpenMM 5-chain docked TCR-pMHC scaffold relaxation worker script.

Runs inside `/opt/micromamba/envs/openmm` (`openmm`, `pdbfixer`, `gemmi`, `numpy`)
to rebuild wild-type TCR germline side chains pruned during Stage 1 threading and
perform a 2-stage restrained GPU L-BFGS minimization in AMBER ff14SB + GBn2.

CLI contract (matching `_openmm_implicit_worker.py`):
    python modal_apps/_openmm_tcr_scaffold_worker.py <input.json> <output.json>
"""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import openmm
from openmm import CustomExternalForce, LocalEnergyMinimizer, Platform, VerletIntegrator, unit
from openmm.app import ForceField, Modeller, NoCutoff, PDBFile
from pdbfixer import PDBFixer

AA3_TO_1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "HSD": "H",
    "HSE": "H",
    "HSP": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "MSE": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

PMHC_CHAINS = ("A", "B", "C")
MHC_CHAINS = ("A", "B")
TCR_CHAINS = ("D", "E")
BACKBONE_ATOMS = ("N", "CA", "C", "O")

K_STRONG = 10460.0  # 25 kcal/mol/A^2 in kJ/mol/nm^2
K_PEP_CA = 4184.0  # 10 kcal/mol/A^2 in kJ/mol/nm^2
K_TCR_CA = 2092.0  # 5 kcal/mol/A^2 in kJ/mol/nm^2

STAGE1_MAX_ITER = 600
STAGE2_MAX_ITER = 1200
MIN_TOLERANCE = 10.0 * unit.kilojoule_per_mole / unit.nanometer


def get_cuda_platform() -> tuple[Platform, str]:
    """Select CUDA (mixed precision) if available, falling back to OpenCL then CPU."""
    for name in ("CUDA", "OpenCL", "CPU"):
        try:
            plat = Platform.getPlatformByName(name)
            if name == "CUDA":
                with contextlib.suppress(Exception):
                    plat.setPropertyDefaultValue("Precision", "mixed")
            return plat, name
        except Exception:
            continue
    plat = Platform.getPlatform(0)
    return plat, plat.getName()


def cif_str_to_pdb_str(cif_str: str) -> str:
    """Convert an mmCIF string to PDB format while preserving chain IDs and numbering."""
    doc = gemmi.cif.read_string(cif_str)
    st = gemmi.make_structure_from_block(doc.sole_block())
    st.remove_hydrogens()
    return st.make_pdb_string()


def _infer_cdr3_span(cif_str: str, chain_id: str, cdr3_seq: str) -> list[int] | None:
    """Locate a 0-based inclusive `[start, end]` CDR3 span inside `chain_id` if present."""
    seq_target = (cdr3_seq or "").strip().upper()
    if not seq_target:
        return None
    doc = gemmi.cif.read_string(cif_str)
    st = gemmi.make_structure_from_block(doc.sole_block())
    for ch in st[0]:
        if ch.name != chain_id:
            continue
        chain_seq = "".join(AA3_TO_1.get(r.name.upper(), "X") for r in ch.get_polymer())
        pos = chain_seq.find(seq_target)
        if pos >= 0:
            return [pos, pos + len(seq_target) - 1]
    return None


def topology_positions_to_dry_cif(
    topology: Any,
    positions: Any,
    bfactor_source_cif: str,
    *,
    keep_waters: bool = False,
    block_name: str | None = None,
) -> str:
    """Serialize an OpenMM topology/positions to a clean dry mmCIF with contiguous numbering."""
    with tempfile.NamedTemporaryFile("w+", suffix=".pdb") as tmp_pdb:
        PDBFile.writeFile(topology, positions, tmp_pdb, keepIds=True)
        tmp_pdb.flush()
        st = gemmi.read_pdb(tmp_pdb.name)

    src_doc = gemmi.cif.read_string(bfactor_source_cif)
    src_st = gemmi.make_structure_from_block(src_doc.sole_block())
    b_map: dict[tuple[str, str], float] = {}
    for ch in src_st[0]:
        for idx, r in enumerate(ch, 1):
            ca = r.find_atom("CA", "*")
            if ca is not None:
                b_map[(ch.name, str(r.seqid.num))] = ca.b_iso
                b_map.setdefault((ch.name, str(idx)), ca.b_iso)

    st.remove_hydrogens()
    if not keep_waters:
        st.remove_waters()

    m = st[0]
    for ch in m:
        idx = 0
        for r in ch:
            if r.name == "HOH":
                continue
            idx += 1
            r.seqid = gemmi.SeqId(str(idx))
            bval = b_map.get((ch.name, str(idx)), 50.0)
            for a in r:
                a.b_iso = bval

    if block_name:
        st.name = block_name
    st.setup_entities()
    return st.make_mmcif_document().as_string()


def _parse_chains_for_qc(cif_str: str) -> dict[str, dict[str, np.ndarray]]:
    doc = gemmi.cif.read_string(cif_str)
    st = gemmi.make_structure_from_block(doc.sole_block())
    chains: dict[str, dict[str, np.ndarray]] = {}
    for ch in st[0]:
        if ch.name not in ("A", "B", "C", "D", "E"):
            continue
        ca: list[list[float]] = []
        heavy: list[list[float]] = []
        for r in ch.get_polymer():
            ca_a = r.find_atom("CA", "*")
            if ca_a is not None:
                ca.append([ca_a.pos.x, ca_a.pos.y, ca_a.pos.z])
            for a in r:
                if not a.is_hydrogen() and a.altloc in ("\x00", " ", "A", ""):
                    heavy.append([a.pos.x, a.pos.y, a.pos.z])
        chains[ch.name] = {
            "ca": np.asarray(ca, dtype=np.float64).reshape(-1, 3),
            "heavy": np.asarray(heavy, dtype=np.float64).reshape(-1, 3),
        }
    return chains


def _concat_chain_coords(
    chains: dict[str, dict[str, np.ndarray]],
    chain_ids: tuple[str, ...],
    key: str,
) -> np.ndarray:
    arrays = [chains[c][key] for c in chain_ids if c in chains and len(chains[c][key]) > 0]
    if not arrays:
        return np.empty((0, 3), dtype=np.float64)
    return np.concatenate(arrays, axis=0)


def _count_inter_clashes(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    cutoff_a: float,
    chunk_size: int = 256,
) -> tuple[int, float | None]:
    """Count atom pairs closer than `cutoff_a` and return `(n_clashes, min_dist_A)`."""
    if len(coords_a) == 0 or len(coords_b) == 0:
        return 0, None
    cutoff_sq = cutoff_a * cutoff_a
    n_clashes = 0
    min_dist_sq = float("inf")
    for start in range(0, len(coords_a), chunk_size):
        block = coords_a[start : start + chunk_size]
        diff = block[:, None, :] - coords_b[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        n_clashes += int(np.sum(dist_sq < cutoff_sq))
        block_min = float(np.min(dist_sq))
        if block_min < min_dist_sq:
            min_dist_sq = block_min
    return n_clashes, round(float(np.sqrt(min_dist_sq)), 4)


def _kabsch_transform(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(R, t)` minimizing `||src @ R.T + t - dst||_2`."""
    cp = src.mean(axis=0)
    cq = dst.mean(axis=0)
    h_mat = (src - cp).T @ (dst - cq)
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    r_mat = vt_mat.T @ u_mat.T
    if np.linalg.det(r_mat) < 0:
        vt_mat[-1, :] *= -1.0
        r_mat = vt_mat.T @ u_mat.T
    t_vec = cq - cp @ r_mat.T
    return r_mat, t_vec


def compute_tcr_scaffold_qc(raw_cif: str, relaxed_cif: str) -> dict[str, Any]:
    """Compute pre/post 5-chain (or 4-chain peptide-stripped) QC metrics."""
    pre = _parse_chains_for_qc(raw_cif)
    post = _parse_chains_for_qc(relaxed_cif)

    pre_tcr_heavy = _concat_chain_coords(pre, TCR_CHAINS, "heavy")
    post_tcr_heavy = _concat_chain_coords(post, TCR_CHAINS, "heavy")
    pre_mhc_heavy = _concat_chain_coords(pre, MHC_CHAINS, "heavy")
    post_mhc_heavy = _concat_chain_coords(post, MHC_CHAINS, "heavy")
    pre_pep_heavy = _concat_chain_coords(pre, (PMHC_CHAINS[2],), "heavy")
    post_pep_heavy = _concat_chain_coords(post, (PMHC_CHAINS[2],), "heavy")

    pep_clashes_pre, pep_min_pre = _count_inter_clashes(pre_tcr_heavy, pre_pep_heavy, 2.2)
    pep_clashes_post, pep_min_post = _count_inter_clashes(post_tcr_heavy, post_pep_heavy, 2.2)
    mhc_clashes_pre, mhc_min_pre = _count_inter_clashes(pre_tcr_heavy, pre_mhc_heavy, 2.0)
    mhc_clashes_post, mhc_min_post = _count_inter_clashes(post_tcr_heavy, post_mhc_heavy, 2.0)

    # Kabsch align on HLA-A groove C-alpha atoms (A:1-180).
    pre_a_ca = pre["A"]["ca"] if "A" in pre else np.empty((0, 3), dtype=np.float64)
    post_a_ca = post["A"]["ca"] if "A" in post else np.empty((0, 3), dtype=np.float64)
    n_grv = min(180, len(pre_a_ca), len(post_a_ca))
    if n_grv < 3:
        raise ValueError(f"Insufficient HLA chain A CA atoms for groove alignment: {n_grv}")
    p_grv = pre_a_ca[:n_grv]
    q_grv = post_a_ca[:n_grv]
    r_mat, t_vec = _kabsch_transform(p_grv, q_grv)

    grv_al = p_grv @ r_mat.T + t_vec
    groove_ca_rmsd = float(np.sqrt(np.mean(np.sum((grv_al - q_grv) ** 2, axis=1))))

    pre_tcr_ca = _concat_chain_coords(pre, TCR_CHAINS, "ca")
    post_tcr_ca = _concat_chain_coords(post, TCR_CHAINS, "ca")
    if len(pre_tcr_ca) == 0 or len(post_tcr_ca) == 0:
        tcr_ca_rmsd = 0.0
    elif len(pre_tcr_ca) == len(post_tcr_ca):
        tcr_al = pre_tcr_ca @ r_mat.T + t_vec
        tcr_ca_rmsd = float(np.sqrt(np.mean(np.sum((tcr_al - post_tcr_ca) ** 2, axis=1))))
    else:
        raise ValueError(
            f"TCR CA atom count mismatch after relaxation: pre={len(pre_tcr_ca)} "
            f"post={len(post_tcr_ca)}"
        )

    has_pep = (
        "C" in pre and "C" in post and len(pre["C"]["ca"]) > 0 and len(post["C"]["ca"]) > 0
    )
    if has_pep:
        pre_pep_ca = pre["C"]["ca"]
        post_pep_ca = post["C"]["ca"]
        if len(pre_pep_ca) != len(post_pep_ca):
            raise ValueError(
                f"Peptide CA atom count mismatch after relaxation: pre={len(pre_pep_ca)} "
                f"post={len(post_pep_ca)}"
            )
        pep_al = pre_pep_ca @ r_mat.T + t_vec
        pep_ca_rmsd = float(np.sqrt(np.mean(np.sum((pep_al - post_pep_ca) ** 2, axis=1))))
    else:
        pep_ca_rmsd = 0.0

    return {
        "has_peptide": has_pep,
        "groove_ca_rmsd_A": round(groove_ca_rmsd, 4),
        "tcr_ca_rmsd_A": round(tcr_ca_rmsd, 4),
        "pep_ca_rmsd_A": round(pep_ca_rmsd, 4),
        "tcr_pep_clashes_pre": pep_clashes_pre,
        "tcr_pep_clashes_post": pep_clashes_post,
        "tcr_mhc_clashes_pre": mhc_clashes_pre,
        "tcr_mhc_clashes_post": mhc_clashes_post,
        "tcr_min_pep_dist_pre_A": pep_min_pre,
        "tcr_min_pep_dist_post_A": pep_min_post,
        "tcr_min_mhc_dist_pre_A": mhc_min_pre,
        "tcr_min_mhc_dist_post_A": mhc_min_post,
    }


def _make_harmonic_restraint_force() -> CustomExternalForce:
    restr = CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    restr.addPerParticleParameter("k")
    restr.addPerParticleParameter("x0")
    restr.addPerParticleParameter("y0")
    restr.addPerParticleParameter("z0")
    return restr


def _is_heavy_atom(atom: Any) -> bool:
    return atom.element is not None and atom.element.symbol != "H"


def relax_single_scaffold(
    job: dict[str, Any],
    ff: ForceField,
    plat: Platform,
) -> dict[str, Any]:
    """Fix missing WT side chains, verify disulfides, and run 2-stage L-BFGS relaxation."""
    t0 = time.perf_counter()
    scaffold_id = str(job["scaffold_id"])
    twin_role = str(job.get("twin_role", "target"))
    raw_path = Path(job["raw_cif"])
    relaxed_path = Path(job["relaxed_cif"])
    relaxed_path.parent.mkdir(parents=True, exist_ok=True)
    is_groove_only = bool(job.get("is_groove_only", False))
    strict_disulfides = bool(job.get("strict_disulfides", True))

    raw_cif_str = raw_path.read_text(encoding="utf-8")
    cdr3a_span = job.get("cdr3a_span") or _infer_cdr3_span(
        raw_cif_str, "D", str(job.get("template_cdr3_alpha", ""))
    )
    cdr3b_span = job.get("cdr3b_span") or _infer_cdr3_span(
        raw_cif_str, "E", str(job.get("template_cdr3_beta", ""))
    )

    pdb_in_str = cif_str_to_pdb_str(raw_cif_str)
    with tempfile.NamedTemporaryFile("w+", suffix=".pdb") as tmp_f:
        tmp_f.write(pdb_in_str)
        tmp_f.flush()
        fixer = PDBFixer(filename=tmp_f.name)
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.findMissingAtoms()
        missing_atoms_added = sum(len(v) for v in fixer.missingAtoms.values())
        fixer.addMissingAtoms()
        fixer.topology.createDisulfideBonds(fixer.positions)
        modeller = Modeller(fixer.topology, fixer.positions)
        modeller.addHydrogens(ff, pH=7.4)

    n_ss = sum(1 for a1, a2 in modeller.topology.bonds() if a1.name == "SG" and a2.name == "SG")
    expected_ss = 3 if is_groove_only else 5
    if n_ss < expected_ss:
        msg = (
            f"Expected >= {expected_ss} disulfide bonds for {scaffold_id} "
            f"(twin_role={twin_role}), found {n_ss}"
        )
        if strict_disulfides:
            raise AssertionError(msg)
        print(f"[OpenMM TCR Scaffold Worker] WARNING: {msg}", flush=True)

    system = ff.createSystem(modeller.topology, nonbondedMethod=NoCutoff, constraints=None)

    # Stage 1: Side-chain packing (600 iterations).
    # Restrain all pMHC heavy atoms (A, B, C) and TCR backbone atoms (D, E: N, CA, C, O).
    pos1_nm = [p.value_in_unit(unit.nanometer) for p in modeller.positions]
    restr1 = _make_harmonic_restraint_force()
    for atom in modeller.topology.atoms():
        if not _is_heavy_atom(atom):
            continue
        chain_id = atom.residue.chain.id
        if chain_id in PMHC_CHAINS or (chain_id in TCR_CHAINS and atom.name in BACKBONE_ATOMS):
            x0, y0, z0 = pos1_nm[atom.index]
            restr1.addParticle(atom.index, [K_STRONG, x0, y0, z0])
    idx1 = system.addForce(restr1)

    sim1 = openmm.app.Simulation(modeller.topology, system, VerletIntegrator(0.001), plat)
    sim1.context.setPositions(modeller.positions)
    s1_e_init = (
        sim1.context.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(unit.kilojoule_per_mole)
    )
    LocalEnergyMinimizer.minimize(
        sim1.context,
        tolerance=MIN_TOLERANCE,
        maxIterations=STAGE1_MAX_ITER,
    )
    state1 = sim1.context.getState(getEnergy=True, getPositions=True)
    s1_e_fin = state1.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    stage1_positions = state1.getPositions()
    system.removeForce(idx1)
    del state1, sim1

    # Stage 2: Interface polish (1200 iterations).
    # Restrain MHC heavy atoms (A, B), peptide CA (C, if present), and TCR CA (D, E).
    pos2_nm = [p.value_in_unit(unit.nanometer) for p in stage1_positions]
    restr2 = _make_harmonic_restraint_force()
    for atom in modeller.topology.atoms():
        chain_id = atom.residue.chain.id
        if chain_id in MHC_CHAINS and _is_heavy_atom(atom):
            k_val = K_STRONG
        elif chain_id == "C" and atom.name == "CA":
            k_val = K_PEP_CA
        elif chain_id in TCR_CHAINS and atom.name == "CA":
            k_val = K_TCR_CA
        else:
            continue
        x0, y0, z0 = pos2_nm[atom.index]
        restr2.addParticle(atom.index, [k_val, x0, y0, z0])
    system.addForce(restr2)

    sim2 = openmm.app.Simulation(modeller.topology, system, VerletIntegrator(0.001), plat)
    sim2.context.setPositions(stage1_positions)
    e_init = (
        sim2.context.getState(getEnergy=True)
        .getPotentialEnergy()
        .value_in_unit(unit.kilojoule_per_mole)
    )
    LocalEnergyMinimizer.minimize(
        sim2.context,
        tolerance=MIN_TOLERANCE,
        maxIterations=STAGE2_MAX_ITER,
    )
    state_fin = sim2.context.getState(getEnergy=True, getPositions=True)
    e_fin = state_fin.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    final_positions = state_fin.getPositions()
    del state_fin, sim2

    relaxed_cif_str = topology_positions_to_dry_cif(
        modeller.topology,
        final_positions,
        raw_cif_str,
        block_name=relaxed_path.stem or scaffold_id,
    )
    relaxed_path.write_text(relaxed_cif_str, encoding="utf-8")

    qc = compute_tcr_scaffold_qc(raw_cif_str, relaxed_cif_str)
    del system, modeller, fixer

    row: dict[str, Any] = {
        "scaffold_id": scaffold_id,
        "twin_role": twin_role,
        "is_groove_only": is_groove_only,
        "cdr3a_span": cdr3a_span,
        "cdr3b_span": cdr3b_span,
        "missing_atoms_added": int(missing_atoms_added),
        "disulfide_bonds": int(n_ss),
        "stage1_energy_initial_kj": round(float(s1_e_init), 2),
        "stage1_energy_final_kj": round(float(s1_e_fin), 2),
        "energy_initial_kj": round(float(e_init), 2),
        "energy_final_kj": round(float(e_fin), 2),
        "delta_energy_kj": round(float(e_fin - e_init), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        **qc,
    }
    for extra_key in ("target_id", "filename", "wt_conformer_id", "rel_out_path"):
        if extra_key in job and job[extra_key] is not None:
            row[extra_key] = job[extra_key]
    return row


def main() -> None:
    """Read input JSON from `sys.argv[1]`, relax all scaffold CIFs, write `sys.argv[2]`."""
    in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads(in_path.read_text(encoding="utf-8"))
    jobs = cfg.get("jobs", [])
    plat, plat_name = get_cuda_platform()
    ff = ForceField("amber14/protein.ff14SB.xml", "implicit/gbn2.xml")
    print(
        f"[OpenMM TCR Scaffold Worker] Platform={plat_name}, jobs={len(jobs)}",
        flush=True,
    )

    results = [relax_single_scaffold(job, ff, plat) for job in jobs]
    out_path.write_text(
        json.dumps({"platform": plat_name, "results": results}),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
