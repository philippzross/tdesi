"""OpenMM implicit-solvent (ff14SB + GBn2) minimization & CA-rebuild worker script."""

from __future__ import annotations

import contextlib
import json
import math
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


def get_cuda_platform() -> tuple[Platform, str]:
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
    doc = gemmi.cif.read_string(cif_str)
    st = gemmi.make_structure_from_block(doc.sole_block())
    return st.make_pdb_string()


def topology_positions_to_dry_cif(
    topology: Any,
    positions: Any,
    bfactor_source_cif: str,
    keep_waters: bool = False,
) -> str:
    with tempfile.NamedTemporaryFile("w+", suffix=".pdb") as tmp_pdb:
        PDBFile.writeFile(topology, positions, tmp_pdb, keepIds=True)
        tmp_pdb.flush()
        st = gemmi.read_pdb(tmp_pdb.name)

    src_doc = gemmi.cif.read_string(bfactor_source_cif)
    src_st = gemmi.make_structure_from_block(src_doc.sole_block())
    b_map: dict[tuple[str, str], float] = {}
    for ch in src_st[0]:
        for r in ch:
            ca = r.find_atom("CA", "*")
            if ca is not None:
                b_map[(ch.name, str(r.seqid.num))] = ca.b_iso

    st.remove_hydrogens()
    if not keep_waters:
        st.remove_waters()

    m = st[0]
    for ch in m:
        for idx, r in enumerate(ch, 1):
            if r.name == "HOH":
                continue
            r.seqid = gemmi.SeqId(str(idx))
            bval = b_map.get((ch.name, str(idx)), 50.0)
            for a in r:
                a.b_iso = bval
    st.setup_entities()
    return st.make_mmcif_document().as_string()


def compute_qc_metrics(raw_cif: str, min_cif: str) -> dict[str, Any]:
    def _parse(cif_str: str) -> dict[str, dict[str, Any]]:
        doc = gemmi.cif.read_string(cif_str)
        st = gemmi.make_structure_from_block(doc.sole_block())
        m = st[0]
        chains: dict[str, dict[str, Any]] = {}
        for ch in m:
            if ch.name not in ("A", "B", "C"):
                continue
            ca = []
            heavy = []
            res_atoms = []
            for r in ch.get_polymer():
                ra: dict[str, np.ndarray] = {}
                ca_a = r.find_atom("CA", "*")
                if ca_a is not None:
                    ca.append([ca_a.pos.x, ca_a.pos.y, ca_a.pos.z])
                for a in r:
                    if not a.is_hydrogen() and a.altloc in ("\x00", " ", "A", ""):
                        xyz = [a.pos.x, a.pos.y, a.pos.z]
                        heavy.append(xyz)
                        if a.name not in ra:
                            ra[a.name] = np.array(xyz, dtype=np.float64)
                res_atoms.append(ra)
            chains[ch.name] = {
                "ca": np.asarray(ca, dtype=np.float64),
                "heavy": np.asarray(heavy, dtype=np.float64),
                "res": res_atoms,
            }
        return chains

    pre = _parse(raw_cif)
    post = _parse(min_cif)

    def _clashes(d: dict[str, dict[str, Any]]) -> dict[str, Any]:
        mhc = np.concatenate(
            [d[c]["heavy"] for c in ("A", "B") if c in d and len(d[c]["heavy"]) > 0], axis=0
        )
        pep = d["C"]["heavy"]
        dists = np.linalg.norm(pep[:, None, :] - mhc[None, :, :], axis=2)
        return {
            "min_dist": round(float(np.min(dists)), 4),
            "clashes_2p2": int(np.sum(dists < 2.2)),
            "clashes_2p0": int(np.sum(dists < 2.0)),
        }

    def _cis(d: dict[str, dict[str, Any]]) -> dict[str, Any]:
        ca = d["C"]["ca"]
        ca_steps = np.linalg.norm(np.diff(ca, axis=0), axis=1)
        short_ca = int(np.sum(ca_steps < 3.4))
        omega_cis = 0
        res_list = d["C"]["res"]
        for i in range(len(res_list) - 1):
            r0, r1 = res_list[i], res_list[i + 1]
            if all(k in r0 for k in ("CA", "C")) and all(k in r1 for k in ("N", "CA")):
                p0, p1, p2, p3 = r0["CA"], r0["C"], r1["N"], r1["CA"]
                b0 = -(p1 - p0)
                b1 = p2 - p1
                b2 = p3 - p2
                b1 /= np.linalg.norm(b1) + 1e-12
                v = b0 - np.dot(b0, b1) * b1
                w = b2 - np.dot(b2, b1) * b1
                omega = math.degrees(math.atan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))
                if abs(omega) < 90.0:
                    omega_cis += 1
        return {
            "short_ca_lt3p4": short_ca,
            "omega_cis": omega_cis,
            "min_ca_step": round(float(np.min(ca_steps)), 3),
            "max_ca_step": round(float(np.max(ca_steps)), 3),
        }

    n_grv = min(180, len(pre["A"]["ca"]), len(post["A"]["ca"]))
    p_grv = pre["A"]["ca"][:n_grv]
    q_grv = post["A"]["ca"][:n_grv]
    cp, cq = p_grv.mean(0), q_grv.mean(0)
    h_mat = (p_grv - cp).T @ (q_grv - cq)
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    r_mat = vt_mat.T @ u_mat.T
    if np.linalg.det(r_mat) < 0:
        vt_mat[-1, :] *= -1.0
        r_mat = vt_mat.T @ u_mat.T
    t_vec = cq - cp @ r_mat.T

    grv_al = p_grv @ r_mat.T + t_vec
    shift_grv_ca = float(np.sqrt(np.mean(np.sum((grv_al - q_grv) ** 2, axis=1))))

    pep_pre_ca = pre["C"]["ca"] @ r_mat.T + t_vec
    shift_pep_ca = float(np.sqrt(np.mean(np.sum((pep_pre_ca - post["C"]["ca"]) ** 2, axis=1))))

    sq_heavy = []
    for r_pre, r_post in zip(pre["C"]["res"], post["C"]["res"], strict=False):
        for aname in sorted(set(r_pre) & set(r_post)):
            xyz_al = r_pre[aname] @ r_mat.T + t_vec
            sq_heavy.append(float(np.sum((xyz_al - r_post[aname]) ** 2)))
    shift_pep_heavy = float(math.sqrt(sum(sq_heavy) / max(1, len(sq_heavy))))

    c_pre = _clashes(pre)
    c_post = _clashes(post)
    cis_pre = _cis(pre)
    cis_post = _cis(post)
    return {
        "shift_groove_ca_A": round(shift_grv_ca, 4),
        "shift_pep_ca_A": round(shift_pep_ca, 4),
        "shift_pep_heavy_A": round(shift_pep_heavy, 4),
        "min_inter_dist_pre_A": c_pre["min_dist"],
        "min_inter_dist_post_A": c_post["min_dist"],
        "clashes_pre_2p2": c_pre["clashes_2p2"],
        "clashes_post_2p2": c_post["clashes_2p2"],
        "clashes_pre_2p0": c_pre["clashes_2p0"],
        "clashes_post_2p0": c_post["clashes_2p0"],
        "cis_short_ca_pre": cis_pre["short_ca_lt3p4"],
        "cis_short_ca_post": cis_post["short_ca_lt3p4"],
        "cis_omega_pre": cis_pre["omega_cis"],
        "cis_omega_post": cis_post["omega_cis"],
        "min_ca_step_post_A": cis_post["min_ca_step"],
        "max_ca_step_post_A": cis_post["max_ca_step"],
    }


def main() -> None:
    in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    cfg = json.loads(in_path.read_text(encoding="utf-8"))
    plat, plat_name = get_cuda_platform()
    ff = ForceField("amber14/protein.ff14SB.xml", "implicit/gbn2.xml")
    print(f"[OpenMM Implicit Worker] Platform={plat_name}, jobs={len(cfg['jobs'])}", flush=True)

    results = []
    for j in cfg["jobs"]:
        t0 = time.perf_counter()
        raw_path = Path(j["raw_cif"])
        min_path = Path(j["min_cif"])
        min_path.parent.mkdir(parents=True, exist_ok=True)
        raw_cif_str = raw_path.read_text(encoding="utf-8")
        is_ca_rebuild = bool(j.get("rebuild_ca_peptide", False))
        is_groove_only = bool(j.get("is_groove_only", False))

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
            missing_atoms = sum(len(v) for v in fixer.missingAtoms.values())
            fixer.addMissingAtoms()
            fixer.topology.createDisulfideBonds(fixer.positions)
            modeller = Modeller(fixer.topology, fixer.positions)
            modeller.addHydrogens(ff, pH=7.4)

        n_ss = sum(
            1 for a1, a2 in modeller.topology.bonds() if a1.name == "SG" and a2.name == "SG"
        )
        expected_ss = 1 if is_groove_only else 3
        if n_ss < expected_ss:
            raise AssertionError(
                f"Expected >= {expected_ss} disulfide bonds for {j['sample_id']}, found {n_ss}"
            )

        pre_stage2_cif = raw_cif_str
        system = ff.createSystem(modeller.topology, nonbondedMethod=NoCutoff, constraints=None)
        pos_nm = [p.value_in_unit(unit.nanometer) for p in modeller.positions]

        if is_ca_rebuild:
            restr1 = CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
            restr1.addPerParticleParameter("k")
            restr1.addPerParticleParameter("x0")
            restr1.addPerParticleParameter("y0")
            restr1.addPerParticleParameter("z0")
            for atom in modeller.topology.atoms():
                if atom.element is None or atom.element.symbol == "H":
                    continue
                if atom.residue.chain.id in ("A", "B"):
                    k_val = 10460.0  # 25 kcal/mol/A^2
                elif atom.residue.chain.id == "C" and atom.name == "CA":
                    k_val = 4184.0   # 10 kcal/mol/A^2
                else:
                    continue
                x0, y0, z0 = pos_nm[atom.index]
                restr1.addParticle(atom.index, [k_val, x0, y0, z0])
            idx1 = system.addForce(restr1)
            sim1 = openmm.app.Simulation(modeller.topology, system, VerletIntegrator(0.001), plat)
            sim1.context.setPositions(modeller.positions)
            LocalEnergyMinimizer.minimize(
                sim1.context,
                tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer,
                maxIterations=600,
            )
            start_positions = sim1.context.getState(getPositions=True).getPositions()
            system.removeForce(idx1)
            del sim1
            if j.get("rebuilt_raw_cif"):
                pre_stage2_cif = topology_positions_to_dry_cif(
                    modeller.topology, start_positions, raw_cif_str
                )
                rebuilt_p = Path(j["rebuilt_raw_cif"])
                rebuilt_p.parent.mkdir(parents=True, exist_ok=True)
                rebuilt_p.write_text(pre_stage2_cif, encoding="utf-8")
        else:
            start_positions = modeller.positions

        pos2_nm = [p.value_in_unit(unit.nanometer) for p in start_positions]
        restr2 = CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        restr2.addPerParticleParameter("k")
        restr2.addPerParticleParameter("x0")
        restr2.addPerParticleParameter("y0")
        restr2.addPerParticleParameter("z0")
        for atom in modeller.topology.atoms():
            if atom.name != "CA":
                continue
            k_val = 4184.0 if (is_groove_only and atom.residue.chain.id == "A") else 2092.0
            x0, y0, z0 = pos2_nm[atom.index]
            restr2.addParticle(atom.index, [k_val, x0, y0, z0])
        system.addForce(restr2)

        sim = openmm.app.Simulation(modeller.topology, system, VerletIntegrator(0.001), plat)
        sim.context.setPositions(start_positions)
        e_init = (
            sim.context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(unit.kilojoule_per_mole)
        )
        LocalEnergyMinimizer.minimize(
            sim.context,
            tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer,
            maxIterations=1500,
        )
        state_fin = sim.context.getState(getEnergy=True, getPositions=True)
        e_fin = state_fin.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        min_pos = state_fin.getPositions()

        min_cif_str = topology_positions_to_dry_cif(modeller.topology, min_pos, pre_stage2_cif)
        min_path.write_text(min_cif_str, encoding="utf-8")

        qc = compute_qc_metrics(pre_stage2_cif, min_cif_str)
        results.append(
            {
                "tool": j["tool"],
                "target_id": j["target_id"],
                "sample_id": j["sample_id"],
                "missing_atoms_added": int(missing_atoms),
                "disulfide_bonds": int(n_ss),
                "energy_initial_kj": round(float(e_init), 2),
                "energy_final_kj": round(float(e_fin), 2),
                "delta_energy_kj": round(float(e_fin - e_init), 2),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
                **qc,
            }
        )

    out_path.write_text(json.dumps({"platform": plat_name, "results": results}), encoding="utf-8")


if __name__ == "__main__":
    main()
