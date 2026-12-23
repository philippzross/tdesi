"""OpenMM explicit-solvent TIP3P + `grand` GCMC + 5 ns NPT MD relaxation worker."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import gemmi
import grand
import mdtraj
import numpy as np
import openmm
from openmm import (
    CustomExternalForce,
    LangevinMiddleIntegrator,
    LocalEnergyMinimizer,
    MonteCarloBarostat,
    Platform,
    VerletIntegrator,
    unit,
)
from openmm.app import (
    PME,
    ForceField,
    HBonds,
    Modeller,
    PDBFile,
    Simulation,
    StateDataReporter,
)
from openmmtools.integrators import BAOABIntegrator
from pdbfixer import PDBFixer
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

AA3TO1 = {
    "ALA": "A",
    "CYS": "C",
    "ASP": "D",
    "GLU": "E",
    "PHE": "F",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LYS": "K",
    "LEU": "L",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "GLN": "Q",
    "ARG": "R",
    "SER": "S",
    "THR": "T",
    "VAL": "V",
    "TRP": "W",
    "TYR": "Y",
}


def get_cuda_platform() -> tuple[Platform, str]:
    for name in ("CUDA", "OpenCL", "CPU"):
        try:
            plat = Platform.getPlatformByName(name)
            if name == "CUDA":
                plat.setPropertyDefaultValue("Precision", "mixed")
            return plat, name
        except Exception:
            continue
    plat = Platform.getPlatform(0)
    return plat, plat.getName()


def prepare_system_nonbonded(system: openmm.System) -> None:
    for f_idx in range(system.getNumForces()):
        force = system.getForce(f_idx)
        if force.__class__.__name__ == "NonbondedForce":
            force.setUseSwitchingFunction(True)
            force.setSwitchingDistance(1.0 * unit.nanometer)
            force.setUseDispersionCorrection(False)


class FastGCMCSphereSampler(grand.samplers.StandardGCMCSphereSampler):
    """O(1)-residue-lookup & NumPy-backed StandardGCMCSphereSampler (identical acceptance)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._res_atom_indices: dict[int, list[int]] = {
            resid: [a.index for a in res.atoms()]
            for resid, res in enumerate(self.topology.residues())
        }

    def insertRandomWater(self):
        ghost_wats = self.getWaterStatusResids(0)
        if len(ghost_wats) == 0:
            self.raiseError(
                "No ghost water molecules left, so insertion moves cannot occur - "
                "add more ghost waters"
            )
        insert_water = int(np.random.choice(ghost_wats))
        atom_indices = self._res_atom_indices[insert_water]

        rand_nums = np.random.randn(3)
        centre_nm = np.asarray(self.sphere_centre.value_in_unit(unit.nanometer), dtype=np.float64)
        rad_nm = float(self.sphere_radius.value_in_unit(unit.nanometer))
        insert_point_nm = centre_nm + (
            rad_nm * np.power(np.random.rand(), 1.0 / 3.0) * rand_nums
        ) / np.linalg.norm(rand_nums)

        rot = grand.utils.random_rotation_matrix()
        pos_nm = np.array(self.positions.value_in_unit(unit.nanometer), dtype=np.float64, copy=True)
        origin_nm = pos_nm[atom_indices[0]].copy()
        for idx_pos, atom_idx in enumerate(atom_indices):
            rel_nm = pos_nm[atom_idx] - origin_nm
            if idx_pos != 0:
                rel_nm = rot @ rel_nm
            pos_nm[atom_idx] = rel_nm + insert_point_nm
        return unit.Quantity(pos_nm, unit.nanometer), insert_water, atom_indices

    def deleteRandomWater(self):
        gcmc_wats = self.getWaterStatusResids(1)
        if len(gcmc_wats) == 0:
            return None, None
        delete_water = int(np.random.choice(gcmc_wats))
        return delete_water, self._res_atom_indices[delete_water]

    def insertionMove(self):
        new_positions, resid, atom_indices = self.insertRandomWater()
        self.adjustSpecificWater(atom_indices, 1.0)
        self.context.setPositions(new_positions)
        final_energy = self.context.getState(getEnergy=True).getPotentialEnergy()
        d_e = float((final_energy - self.energy) / self.kT)
        acc_prob = math.exp(min(700.0, self.B - d_e)) / (self.N + 1)
        self.acceptance_probabilities.append(acc_prob)
        if acc_prob < np.random.rand() or np.isnan(acc_prob):
            self.adjustSpecificWater(atom_indices, 0.0)
            self.context.setPositions(self.positions)
        else:
            self.positions = new_positions
            self.setWaterStatus(resid, 1)
            self.N += 1
            self.n_accepted += 1
            self.energy = final_energy
        return None


def add_periodic_ca_restraint(
    system: openmm.System,
    topology: Any,
    ref_positions: Any,
    k_by_chain: dict[str, float],
) -> int:
    pos_nm = [p.value_in_unit(unit.nanometer) for p in ref_positions]
    restr = CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
    restr.addPerParticleParameter("k")
    restr.addPerParticleParameter("x0")
    restr.addPerParticleParameter("y0")
    restr.addPerParticleParameter("z0")
    for atom in topology.atoms():
        if atom.name != "CA":
            continue
        k_val = k_by_chain.get(atom.residue.chain.id, 0.0)
        if k_val <= 0.0:
            continue
        x0, y0, z0 = pos_nm[atom.index]
        restr.addParticle(atom.index, [float(k_val), x0, y0, z0])
    return system.addForce(restr)


def _canon_offset(seq: str) -> int:
    """Return 0 if canonical sequence starts at Gly1 (GSHSM), or 1 if it starts at Ser2 (SHSMR)."""
    if seq.startswith("SHSMR"):
        return 1
    return 0


def find_groove_reference_atoms(topology: Any) -> list[dict[str, Any]]:
    """Select conserved HLA-A*02:01 groove CA atoms dynamically for grand GCMC sphere."""
    chain0 = list(topology.chains())[0]
    res_list = list(chain0.residues())
    seq0 = "".join(AA3TO1.get(r.name, "X") for r in res_list)
    offset = _canon_offset(seq0)
    canon_targets = [70, 97, 155]
    refs = []
    for c_pos in canon_targets:
        idx0 = c_pos - 1 - offset
        idx0 = max(0, min(len(res_list) - 1, idx0))
        r = res_list[idx0]
        refs.append({"name": "CA", "resname": r.name, "resid": str(r.id), "chain": 0})
    return refs


def extract_canon_groove_map(structure_model: gemmi.Model) -> dict[int, np.ndarray]:
    """Return {canonical_pos (1..180): CA xyz} for Chain A by sequence prefix offset."""
    poly = list(structure_model["A"].get_polymer())
    seq = "".join(AA3TO1.get(r.name, "X") for r in poly)
    offset = _canon_offset(seq)
    out: dict[int, np.ndarray] = {}
    for i, r in enumerate(poly):
        canon_pos = offset + 1 + i
        if 1 <= canon_pos <= 180 and "CA" in r:
            ca = r["CA"][0]
            out[canon_pos] = np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=np.float64)
    return out


def extract_top_groove_atom_map(topology: Any) -> dict[int, int]:
    """Return {canonical_pos (1..180): OpenMM atom_index} for Chain A CA atoms."""
    chain0 = [c for c in topology.chains() if c.id == "A"][0]
    res_list = list(chain0.residues())
    seq = "".join(AA3TO1.get(r.name, "X") for r in res_list)
    offset = _canon_offset(seq)
    out: dict[int, int] = {}
    for i, r in enumerate(res_list):
        canon_pos = offset + 1 + i
        if 1 <= canon_pos <= 180:
            for a in r.atoms():
                if a.name == "CA":
                    out[canon_pos] = a.index
                    break
    return out


def kabsch_transform(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cp, cq = mobile.mean(0), target.mean(0)
    h_mat = (mobile - cp).T @ (target - cq)
    u_mat, _, vt_mat = np.linalg.svd(h_mat)
    r_mat = vt_mat.T @ u_mat.T
    if np.linalg.det(r_mat) < 0:
        vt_mat[-1, :] *= -1.0
        r_mat = vt_mat.T @ u_mat.T
    t_vec = cq - cp @ r_mat.T
    return r_mat, t_vec


def write_dry_and_hydrated_cif(
    topology: Any,
    positions_nm: np.ndarray,
    box_vectors_nm: np.ndarray,
    raw_source_cif: str,
    hydration_sites: list[dict[str, Any]],
    out_dry_cif: Path,
    out_hydrated_cif: Path,
) -> tuple[int, float]:
    """Write normalized dry and hydrated (conserved Chain W waters) mmCIFs and verify clashes."""
    with tempfile.NamedTemporaryFile("w+", suffix=".pdb") as tmp_pdb:
        pos_q = [
            openmm.Vec3(float(p[0]), float(p[1]), float(p[2])) for p in positions_nm
        ] * unit.nanometer
        mod_out = Modeller(topology, pos_q)
        non_prot = [
            r
            for r in mod_out.topology.residues()
            if r.chain.id not in ("A", "B", "C") or r.name in ("HOH", "NA", "CL")
        ]
        if non_prot:
            mod_out.delete(non_prot)
        mod_out.topology.setPeriodicBoxVectors(None)
        PDBFile.writeFile(mod_out.topology, mod_out.positions, tmp_pdb, keepIds=True)
        tmp_pdb.flush()
        st = gemmi.read_pdb(tmp_pdb.name)

    st.remove_waters()
    st.remove_hydrogens()
    m = st[0]
    for cname in [c.name for c in m if c.name not in ("A", "B", "C")]:
        m.remove_chain(cname)
    for cname in ("A", "B", "C"):
        ch = m.find_chain(cname)
        if ch is None:
            continue
        cas = []
        for r in ch.get_polymer():
            ca = r.find_atom("CA", "*")
            if ca is not None:
                cas.append([ca.pos.x, ca.pos.y, ca.pos.z])
        if len(cas) >= 2:
            ca_arr = np.asarray(cas, dtype=np.float64)
            max_step = float(np.max(np.linalg.norm(np.diff(ca_arr, axis=0), axis=1)))
            if max_step >= 4.5:
                raise RuntimeError(f"Chain {cname} PBC tear: max CA-CA={max_step:.2f}A")

    src_doc = gemmi.cif.read_string(raw_source_cif)
    src_st = gemmi.make_structure_from_block(src_doc.sole_block())
    for cname in ("A", "B", "C"):
        if m.find_chain(cname) is None or src_st[0].find_chain(cname) is None:
            continue
        src_res = list(src_st[0][cname].get_polymer())
        dst_res = list(m[cname].get_polymer())
        for sr, dr in zip(src_res, dst_res, strict=False):
            dr.seqid = sr.seqid
            ca_s = sr.find_atom("CA", "*")
            bval = ca_s.b_iso if ca_s is not None else 50.0
            for a in dr:
                a.b_iso = bval

    # Measure final post-MD heavy-atom clashes (< 2.0 A) between Peptide C and MHC A+B
    pep_h = np.array(
        [[a.pos.x, a.pos.y, a.pos.z] for r in m["C"] for a in r if not a.is_hydrogen()],
        dtype=np.float64,
    )
    mhc_h = np.array(
        [
            [a.pos.x, a.pos.y, a.pos.z]
            for cname in ("A", "B")
            if m.find_chain(cname) is not None
            for r in m[cname]
            for a in r
            if not a.is_hydrogen()
        ],
        dtype=np.float64,
    )
    dmat = np.linalg.norm(pep_h[:, None, :] - mhc_h[None, :, :], axis=2)
    n_clash_2p0 = int(np.sum(dmat < 2.0))
    min_dist = float(np.min(dmat))

    st.setup_entities()
    out_dry_cif.parent.mkdir(parents=True, exist_ok=True)
    out_dry_cif.write_text(st.make_mmcif_document().as_string(), encoding="utf-8")

    st_hyd = st.clone()
    ch_w = gemmi.Chain("W")
    for idx, site in enumerate(hydration_sites, 1):
        rw = gemmi.Residue()
        rw.name = "HOH"
        rw.seqid = gemmi.SeqId(str(idx))
        rw.entity_type = gemmi.EntityType.Water
        atom = gemmi.Atom()
        atom.name = "O"
        atom.element = gemmi.Element("O")
        atom.pos = gemmi.Position(*site["center_A"])
        atom.occ = round(float(site["occupancy"]), 3)
        rmsf = float(site.get("rmsf_A", 0.5))
        atom.b_iso = round(float(min(99.0, 26.3 * (rmsf**2))), 2)
        rw.add_atom(atom)
        ch_w.add_residue(rw)
    if len(ch_w) > 0:
        st_hyd[0].add_chain(ch_w)
    st_hyd.setup_entities()
    out_hydrated_cif.parent.mkdir(parents=True, exist_ok=True)
    out_hydrated_cif.write_text(st_hyd.make_mmcif_document().as_string(), encoding="utf-8")
    return n_clash_2p0, min_dist


def main() -> None:
    in_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    j = json.loads(in_path.read_text(encoding="utf-8"))
    t_total_start = time.perf_counter()

    plat, plat_name = get_cuda_platform()
    ff = ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
    raw_cif_str = Path(j["input_cif"]).read_text(encoding="utf-8")
    fast_verify = bool(j.get("fast_verify_only", False))
    n_ns = 0.04 if fast_verify else float(j.get("prod_ns", 5.0))
    uvt1_init, uvt1_cycles, uvt1_per, uvt1_md = (
        (20, 1, 20, 5) if fast_verify else (500, 20, 100, 50)
    )
    npt1_steps, npt2_steps = (100, 100) if fast_verify else (25000, 50000)
    uvt2_cycles, uvt2_md, uvt2_per = (2, 50, 10) if fast_verify else (50, 1000, 50)
    state_rep_int = 50 if fast_verify else 5000
    n_steps_per_frame_cfg = 50 if fast_verify else 5000
    min0_iters = 1500
    pol_iters = 50 if fast_verify else 200
    temp_k = float(j.get("temperature_k", 300.0)) * unit.kelvin

    doc = gemmi.cif.read_string(raw_cif_str)
    st_in = gemmi.make_structure_from_block(doc.sole_block())
    with tempfile.NamedTemporaryFile("w+", suffix=".pdb") as tmp_pdb:
        tmp_pdb.write(st_in.make_pdb_string())
        tmp_pdb.flush()
        fixer = PDBFixer(filename=tmp_pdb.name)
        fixer.findMissingResidues()
        fixer.missingResidues = {}
        fixer.findNonstandardResidues()
        fixer.replaceNonstandardResidues()
        fixer.findMissingAtoms()
        fixer.addMissingAtoms()
        fixer.topology.createDisulfideBonds(fixer.positions)
        modeller = Modeller(fixer.topology, fixer.positions)
        modeller.addHydrogens(ff, pH=7.4)

    n_ss = sum(
        1 for a1, a2 in modeller.topology.bonds() if a1.name == "SG" and a2.name == "SG"
    )
    if n_ss < 3:
        raise AssertionError(f"Expected >= 3 disulfide bonds before solvation, found {n_ss}")

    # Principal-axis alignment before solvation cuts box volume (~85.7k -> ~50k atoms)
    all_pos_nm = np.array(
        [p.value_in_unit(unit.nanometer) for p in modeller.positions], dtype=np.float64
    )
    heavy_idx = [
        a.index
        for a in modeller.topology.atoms()
        if a.element is not None and a.element.symbol != "H"
    ]
    com_nm = all_pos_nm[heavy_idx].mean(axis=0)
    _, _, vt = np.linalg.svd(all_pos_nm[heavy_idx] - com_nm, full_matrices=False)
    if np.linalg.det(vt) < 0:
        vt[-1, :] *= -1.0
    rot_pos_nm = (all_pos_nm - com_nm) @ vt.T
    modeller.positions = [
        openmm.Vec3(float(row[0]), float(row[1]), float(row[2])) for row in rot_pos_nm
    ] * unit.nanometer

    modeller.addSolvent(
        ff,
        model="tip3p",
        padding=0.9 * unit.nanometer,
        ionicStrength=0.15 * unit.molar,
        neutralize=True,
    )
    ref_atoms = find_groove_reference_atoms(modeller.topology)
    print(
        f"[{j['medoid_id']}] Solvated atoms={modeller.topology.getNumAtoms()}, "
        f"disulfides={n_ss}, platform={plat_name}, ref_atoms={ref_atoms}",
        flush=True,
    )

    start_top = modeller.topology
    start_pos = modeller.positions
    start_box = start_top.getPeriodicBoxVectors()

    # Phase 0: Solvated restrained energy minimization
    sys0 = ff.createSystem(
        start_top, nonbondedMethod=PME, nonbondedCutoff=1.2 * unit.nanometer, constraints=HBonds
    )
    prepare_system_nonbonded(sys0)
    add_periodic_ca_restraint(sys0, start_top, start_pos, {"A": 4184.0, "B": 4184.0, "C": 4184.0})
    sim0 = Simulation(
        start_top,
        sys0,
        LangevinMiddleIntegrator(temp_k, 1.0 / unit.picosecond, 0.002 * unit.picosecond),
        plat,
    )
    sim0.context.setPeriodicBoxVectors(*start_box)
    sim0.context.setPositions(start_pos)
    LocalEnergyMinimizer.minimize(
        sim0.context,
        tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer,
        maxIterations=min0_iters,
    )
    pos0 = sim0.context.getState(getPositions=True, enforcePeriodicBox=True).getPositions()
    del sim0, sys0

    # =========================================================================
    # Phase 1: GCMC UVT1 (Solvated-start 10.0 A sphere, 2,500 fast GCMC moves)
    # =========================================================================
    t_gcmc_start = time.perf_counter()
    work_dir = Path(tempfile.mkdtemp(prefix="gcmc_"))
    top1, pos1, ghosts1 = grand.utils.add_ghosts(start_top, pos0, ff="tip3p", n=60, pdb=None)
    top1.setPeriodicBoxVectors(start_box)
    sys1 = ff.createSystem(
        top1, nonbondedMethod=PME, nonbondedCutoff=1.2 * unit.nanometer, constraints=HBonds
    )
    prepare_system_nonbonded(sys1)
    add_periodic_ca_restraint(sys1, top1, pos0, {"A": 2092.0, "B": 2092.0, "C": 2092.0})
    gcmc1 = FastGCMCSphereSampler(
        system=sys1,
        topology=top1,
        temperature=temp_k,
        referenceAtoms=ref_atoms,
        sphereRadius=10.0 * unit.angstroms,
        excessChemicalPotential=-6.09 * unit.kilocalorie_per_mole,
        standardVolume=30.345 * unit.angstroms**3,
        ghostFile=str(work_dir / "uvt1_ghosts.txt"),
        log=str(work_dir / "uvt1.log"),
        overwrite=True,
    )
    integ1 = BAOABIntegrator(temp_k, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    sim1 = Simulation(top1, sys1, integ1, plat)
    sim1.context.setPeriodicBoxVectors(*start_box)
    sim1.context.setPositions(pos1)
    sim1.context.setVelocitiesToTemperature(temp_k)
    gcmc1.initialise(sim1.context, ghosts1)

    gcmc1.move(sim1.context, uvt1_init)
    uvt1_n_trace = [int(gcmc1.N)]
    uvt1_log_every = max(1, uvt1_cycles // 4)
    for cyc in range(uvt1_cycles):
        gcmc1.move(sim1.context, uvt1_per)
        sim1.step(uvt1_md)
        uvt1_n_trace.append(int(gcmc1.N))
        if (cyc + 1) % uvt1_log_every == 0:
            print(
                f"[{j['medoid_id']}] UVT1 cycle {cyc + 1}/{uvt1_cycles}: N_sphere={gcmc1.N}",
                flush=True,
            )

    uvt1_acc = float(gcmc1.n_accepted) / max(1, int(gcmc1.n_moves))
    ghost_resids1 = gcmc1.getWaterStatusResids(0)
    pos1_clean = sim1.context.getState(getPositions=True, enforcePeriodicBox=True).getPositions()
    del sim1, sys1, gcmc1, integ1
    top2_in, pos2_in = grand.utils.remove_ghosts(
        top1, pos1_clean, ghosts=ghost_resids1, pdb=None
    )
    top2_in.setPeriodicBoxVectors(start_box)
    print(
        f"[{j['medoid_id']}] UVT1 done: N_sphere={uvt1_n_trace[-1]} "
        f"({uvt1_n_trace[0]}->{uvt1_n_trace[-1]}), accept={100 * uvt1_acc:.2f}%",
        flush=True,
    )

    # =========================================================================
    # Phase 2: Staged NPT equilibration (150 ps total: 50 ps + 100 ps)
    # =========================================================================
    sys2a = ff.createSystem(
        top2_in, nonbondedMethod=PME, nonbondedCutoff=1.2 * unit.nanometer, constraints=HBonds
    )
    prepare_system_nonbonded(sys2a)
    add_periodic_ca_restraint(sys2a, top2_in, pos2_in, {"A": 836.8, "B": 836.8, "C": 836.8})
    sys2a.addForce(MonteCarloBarostat(1.0 * unit.bar, temp_k, 25))
    sim2a = Simulation(
        top2_in,
        sys2a,
        BAOABIntegrator(temp_k, 1.0 / unit.picosecond, 0.002 * unit.picosecond),
        plat,
    )
    sim2a.context.setPeriodicBoxVectors(*start_box)
    sim2a.context.setPositions(pos2_in)
    sim2a.context.setVelocitiesToTemperature(temp_k)
    sim2a.step(npt1_steps)
    st2a = sim2a.context.getState(getPositions=True, enforcePeriodicBox=True)
    pos2a, box2a = st2a.getPositions(), st2a.getPeriodicBoxVectors()
    del sim2a, sys2a

    sys2b = ff.createSystem(
        top2_in, nonbondedMethod=PME, nonbondedCutoff=1.2 * unit.nanometer, constraints=HBonds
    )
    prepare_system_nonbonded(sys2b)
    add_periodic_ca_restraint(sys2b, top2_in, pos2a, {"A": 209.2, "B": 209.2, "C": 209.2})
    sys2b.addForce(MonteCarloBarostat(1.0 * unit.bar, temp_k, 25))
    sim2b = Simulation(
        top2_in,
        sys2b,
        BAOABIntegrator(temp_k, 1.0 / unit.picosecond, 0.002 * unit.picosecond),
        plat,
    )
    sim2b.context.setPeriodicBoxVectors(*box2a)
    sim2b.context.setPositions(pos2a)
    sim2b.context.setVelocitiesToTemperature(temp_k)
    sim2b.step(npt2_steps)
    st2b = sim2b.context.getState(getPositions=True, enforcePeriodicBox=True)
    pos2_out, box2_out = st2b.getPositions(), st2b.getPeriodicBoxVectors()
    del sim2b, sys2b

    # =========================================================================
    # Phase 3: GCMC UVT2 at NPT volume & free peptide (100 ps + 2,500 moves)
    # =========================================================================
    top3, pos3, ghosts3 = grand.utils.add_ghosts(top2_in, pos2_out, ff="tip3p", n=40, pdb=None)
    top3.setPeriodicBoxVectors(box2_out)
    sys3 = ff.createSystem(
        top3, nonbondedMethod=PME, nonbondedCutoff=1.2 * unit.nanometer, constraints=HBonds
    )
    prepare_system_nonbonded(sys3)
    add_periodic_ca_restraint(sys3, top3, pos2_out, {"A": 209.2})
    gcmc3 = FastGCMCSphereSampler(
        system=sys3,
        topology=top3,
        temperature=temp_k,
        referenceAtoms=ref_atoms,
        sphereRadius=10.0 * unit.angstroms,
        excessChemicalPotential=-6.09 * unit.kilocalorie_per_mole,
        standardVolume=30.345 * unit.angstroms**3,
        ghostFile=str(work_dir / "uvt2_ghosts.txt"),
        log=str(work_dir / "uvt2.log"),
        overwrite=True,
    )
    integ3 = BAOABIntegrator(temp_k, 1.0 / unit.picosecond, 0.002 * unit.picosecond)
    sim3 = Simulation(top3, sys3, integ3, plat)
    sim3.context.setPeriodicBoxVectors(*box2_out)
    sim3.context.setPositions(pos3)
    sim3.context.setVelocitiesToTemperature(temp_k)
    gcmc3.initialise(sim3.context, ghosts3)

    uvt2_n_trace = [int(gcmc3.N)]
    uvt2_log_every = max(1, uvt2_cycles // 5)
    for cyc in range(uvt2_cycles):
        sim3.step(uvt2_md)
        gcmc3.move(sim3.context, uvt2_per)
        uvt2_n_trace.append(int(gcmc3.N))
        if (cyc + 1) % uvt2_log_every == 0:
            print(
                f"[{j['medoid_id']}] UVT2 cycle {cyc + 1}/{uvt2_cycles}: N_sphere={gcmc3.N}",
                flush=True,
            )

    uvt2_acc = float(gcmc3.n_accepted) / max(1, int(gcmc3.n_moves))
    ghost_resids3 = gcmc3.getWaterStatusResids(0)
    pos3_clean = sim3.context.getState(getPositions=True, enforcePeriodicBox=True).getPositions()
    del sim3, sys3, gcmc3, integ3
    top4, pos4 = grand.utils.remove_ghosts(top3, pos3_clean, ghosts=ghost_resids3, pdb=None)
    top4.setPeriodicBoxVectors(box2_out)
    t_gcmc_elapsed = time.perf_counter() - t_gcmc_start
    print(
        f"[{j['medoid_id']}] UVT2 done: N_sphere={uvt2_n_trace[-1]}, "
        f"accept={100 * uvt2_acc:.2f}%, equil={t_gcmc_elapsed:.1f}s",
        flush=True,
    )

    # =========================================================================
    # Phase 4: Unrestrained Production NPT MD (5.0 ns, 4 fs HMR, 250 frames)
    # =========================================================================
    t_prod_start = time.perf_counter()
    sys4 = ff.createSystem(
        top4,
        nonbondedMethod=PME,
        nonbondedCutoff=1.2 * unit.nanometer,
        constraints=HBonds,
        hydrogenMass=3.0 * unit.amu,
    )
    prepare_system_nonbonded(sys4)
    sys4.addForce(MonteCarloBarostat(1.0 * unit.bar, temp_k, 25))
    integ4 = LangevinMiddleIntegrator(temp_k, 1.0 / unit.picosecond, 0.004 * unit.picosecond)
    sim4 = Simulation(top4, sys4, integ4, plat)
    sim4.context.setPeriodicBoxVectors(*box2_out)
    sim4.context.setPositions(pos4)
    sim4.context.setVelocitiesToTemperature(temp_k)

    top_md = mdtraj.Topology.from_openmm(top4)
    top_grv_map = extract_top_groove_atom_map(top4)
    pep_ca_idx = np.array(
        [a.index for a in top4.atoms() if a.residue.chain.id == "C" and a.name == "CA"],
        dtype=int,
    )
    pep_heavy_idx = np.array(
        [
            a.index
            for a in top4.atoms()
            if a.residue.chain.id == "C" and a.element is not None and a.element.symbol != "H"
        ],
        dtype=int,
    )
    mhc_heavy_idx = np.array(
        [
            a.index
            for a in top4.atoms()
            if a.residue.chain.id in ("A", "B")
            and a.element is not None
            and a.element.symbol != "H"
        ],
        dtype=int,
    )
    wat_o_idx = np.array(
        [a.index for a in top4.atoms() if a.residue.name == "HOH" and a.name == "O"],
        dtype=int,
    )
    save_xtc = j.get("out_xtc")
    rep_state = work_dir / "prod_state.csv"
    sim4.reporters.append(
        StateDataReporter(
            str(rep_state),
            state_rep_int,
            step=True,
            time=True,
            potentialEnergy=True,
            temperature=True,
            density=True,
        )
    )

    # Build canonical groove alignment sets explicitly by canon_pos (handles missing G1 in 9X7U)
    start_m = st_in[0]
    start_grv_map = extract_canon_groove_map(start_m)
    start_pep_ca_A = np.array(
        [
            [r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z]
            for r in start_m["C"].get_polymer()
        ],
        dtype=np.float64,
    )

    cryst_doc = gemmi.cif.read_string(Path(j["crystal_cif"]).read_text(encoding="utf-8"))
    cryst_m = gemmi.make_structure_from_block(cryst_doc.sole_block())[0]
    cryst_grv_map = extract_canon_groove_map(cryst_m)
    cryst_pep_ca_A = np.array(
        [
            [r["CA"][0].pos.x, r["CA"][0].pos.y, r["CA"][0].pos.z]
            for r in cryst_m["C"].get_polymer()
        ],
        dtype=np.float64,
    )

    common_top_start = sorted(set(top_grv_map) & set(start_grv_map))
    idx_top_start = np.array([top_grv_map[k] for k in common_top_start], dtype=int)
    ref_start_grv = np.array([start_grv_map[k] for k in common_top_start], dtype=np.float64)

    common_top_cryst = sorted(set(top_grv_map) & set(cryst_grv_map))
    idx_top_cryst = np.array([top_grv_map[k] for k in common_top_cryst], dtype=int)
    ref_cryst_grv = np.array([cryst_grv_map[k] for k in common_top_cryst], dtype=np.float64)

    common_start_cryst = sorted(set(start_grv_map) & set(cryst_grv_map))
    r_sc, t_sc = kabsch_transform(
        np.array([start_grv_map[k] for k in common_start_cryst], dtype=np.float64),
        np.array([cryst_grv_map[k] for k in common_start_cryst], dtype=np.float64),
    )

    # Extract 9X7U crystallographic bridging waters (<=4.0 A to both Peptide C and Heavy A)
    cryst_wat_raw = np.array(
        [
            [a.pos.x, a.pos.y, a.pos.z]
            for ch in cryst_m
            for r in ch
            if r.name == "HOH"
            for a in r
            if a.element.name == "O"
        ],
        dtype=np.float64,
    )
    cryst_pep_heavy_A = np.array(
        [
            [a.pos.x, a.pos.y, a.pos.z]
            for r in cryst_m["C"].get_polymer()
            for a in r
            if not a.is_hydrogen()
        ],
        dtype=np.float64,
    )
    cryst_h_heavy_A = np.array(
        [
            [a.pos.x, a.pos.y, a.pos.z]
            for r in cryst_m["A"].get_polymer()
            for a in r
            if not a.is_hydrogen()
        ],
        dtype=np.float64,
    )
    cryst_bridges = np.empty((0, 3), dtype=np.float64)
    if len(cryst_wat_raw) > 0:
        dp_c = np.min(
            np.linalg.norm(cryst_wat_raw[:, None, :] - cryst_pep_heavy_A[None, :, :], axis=2),
            axis=1,
        )
        dh_c = np.min(
            np.linalg.norm(cryst_wat_raw[:, None, :] - cryst_h_heavy_A[None, :, :], axis=2),
            axis=1,
        )
        cryst_bridges = cryst_wat_raw[(dp_c <= 4.0) & (dh_c <= 4.0)]

    n_steps_per_frame = n_steps_per_frame_cfg  # 20 ps at 4 fs (HMR 3.0 amu) unless fast_verify
    n_frames = max(1, int(round((n_ns * 1000.0) / 20.0)))
    frames_pos_nm: list[np.ndarray] = []
    frames_box_nm: list[np.ndarray] = []
    pep_ca_aligned_start: list[np.ndarray] = []
    pep_heavy_aligned_start: list[np.ndarray] = []
    rmsd_vs_start_ts: list[float] = []
    rmsd_vs_crystal_ts: list[float] = []
    wat_obs_coords_startframe: list[np.ndarray] = []
    wat_obs_frames: list[int] = []
    solute_heavy_idx = np.concatenate([mhc_heavy_idx, pep_heavy_idx])
    chain_a_idx = np.array(
        [a.index for a in top4.atoms() if a.residue.chain.id == "A"], dtype=int
    )
    chain_b_idx = np.array(
        [a.index for a in top4.atoms() if a.residue.chain.id == "B"], dtype=int
    )
    chain_c_idx = np.array(
        [a.index for a in top4.atoms() if a.residue.chain.id == "C"], dtype=int
    )

    for f_idx in range(n_frames):
        sim4.step(n_steps_per_frame)
        st_f = sim4.context.getState(getPositions=True, enforcePeriodicBox=True)
        pos_nm = st_f.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        bv_nm = np.array(
            [v.value_in_unit(unit.nanometer) for v in st_f.getPeriodicBoxVectors()],
            dtype=np.float64,
        )
        pos_A = pos_nm * 10.0

        box_diag_A = np.diag(bv_nm) * 10.0
        pos_unwrapped_A = pos_A.copy()
        com_a = np.mean(pos_unwrapped_A[chain_a_idx], axis=0)
        grv_center = np.mean(pos_unwrapped_A[idx_top_start], axis=0)
        if len(chain_b_idx) > 0:
            shift_b = box_diag_A * np.round(
                (np.mean(pos_unwrapped_A[chain_b_idx], axis=0) - com_a) / box_diag_A
            )
            pos_unwrapped_A[chain_b_idx] -= shift_b[None, :]
        if len(chain_c_idx) > 0:
            shift_c = box_diag_A * np.round(
                (np.mean(pos_unwrapped_A[chain_c_idx], axis=0) - grv_center) / box_diag_A
            )
            pos_unwrapped_A[chain_c_idx] -= shift_c[None, :]

        frames_pos_nm.append(pos_unwrapped_A / 10.0)
        frames_box_nm.append(bv_nm)

        r_s, t_s = kabsch_transform(pos_unwrapped_A[idx_top_start], ref_start_grv)
        pep_ca_s = pos_unwrapped_A[pep_ca_idx] @ r_s.T + t_s
        pep_h_s = pos_unwrapped_A[pep_heavy_idx] @ r_s.T + t_s
        pep_ca_aligned_start.append(pep_ca_s)
        pep_heavy_aligned_start.append(pep_h_s)
        rmsd_vs_start_ts.append(
            round(float(np.sqrt(np.mean(np.sum((pep_ca_s - start_pep_ca_A) ** 2, axis=1)))), 4)
        )

        r_c, t_c = kabsch_transform(pos_unwrapped_A[idx_top_cryst], ref_cryst_grv)
        pep_ca_c = pos_unwrapped_A[pep_ca_idx] @ r_c.T + t_c
        rmsd_vs_crystal_ts.append(
            round(float(np.sqrt(np.mean(np.sum((pep_ca_c - cryst_pep_ca_A) ** 2, axis=1)))), 4)
        )

        if f_idx >= n_frames // 2:
            delta_w = pos_A[wat_o_idx] - grv_center[None, :]
            delta_w -= box_diag_A[None, :] * np.round(delta_w / box_diag_A[None, :])
            w_xyz = grv_center[None, :] + delta_w
            p_min = pos_unwrapped_A[pep_heavy_idx].min(axis=0) - 4.2
            p_max = pos_unwrapped_A[pep_heavy_idx].max(axis=0) + 4.2
            w_cand = w_xyz[np.all((w_xyz >= p_min) & (w_xyz <= p_max), axis=1)]
            if len(w_cand) > 0:
                d_pw = np.min(
                    np.linalg.norm(
                        w_cand[:, None, :] - pos_unwrapped_A[pep_heavy_idx][None, :, :], axis=2
                    ),
                    axis=1,
                )
                w_near = w_cand[d_pw <= 4.0]
                if len(w_near) > 0:
                    w_near_s = w_near @ r_s.T + t_s
                    for wpt in w_near_s:
                        wat_obs_coords_startframe.append(wpt)
                        wat_obs_frames.append(f_idx)
        if (f_idx + 1) % 50 == 0:
            print(
                f"[{j['medoid_id']}] Prod MD {(f_idx + 1) * 0.02:.1f}/{n_ns:.1f} ns "
                f"(elapsed={time.perf_counter() - t_prod_start:.1f}s, "
                f"rmsd_cryst={rmsd_vs_crystal_ts[-1]:.3f}A)",
                flush=True,
            )

    t_prod_elapsed = time.perf_counter() - t_prod_start
    del sim4, sys4, integ4

    if any(math.isnan(x) for x in rmsd_vs_crystal_ts):
        raise RuntimeError(f"NaN detected in MD trajectory for {j['medoid_id']}")

    half = n_frames // 2
    sub_h = np.stack(pep_heavy_aligned_start[half:], axis=0)
    n_sub = sub_h.shape[0]
    pw_mat = np.zeros((n_sub, n_sub), dtype=np.float64)
    for a in range(n_sub):
        diff = sub_h - sub_h[a : a + 1]
        pw_mat[a] = np.sqrt(np.mean(np.sum(diff**2, axis=2), axis=1))
    best_rel_idx = int(np.argmin(pw_mat.mean(axis=1)))
    medoid_frame_idx = half + best_rel_idx

    sub_ca = np.stack(pep_ca_aligned_start[half:], axis=0)
    mean_ca = sub_ca.mean(axis=0, keepdims=True)
    pep_rmsf = np.sqrt(np.mean(np.sum((sub_ca - mean_ca) ** 2, axis=2), axis=0))

    # Gentle restrained 200-step polish on selected trajectory medoid frame to remove thermal jitter
    med_raw_nm = frames_pos_nm[medoid_frame_idx]
    med_box_nm = frames_box_nm[medoid_frame_idx]
    sys_pol = ff.createSystem(
        top4, nonbondedMethod=PME, nonbondedCutoff=1.2 * unit.nanometer, constraints=None
    )
    prepare_system_nonbonded(sys_pol)
    pol_pos_q = unit.Quantity(med_raw_nm, unit.nanometer)
    add_periodic_ca_restraint(sys_pol, top4, pol_pos_q, {"A": 8368.0, "B": 8368.0, "C": 8368.0})
    sim_pol = Simulation(top4, sys_pol, VerletIntegrator(0.001), plat)
    sim_pol.context.setPeriodicBoxVectors(
        *[openmm.Vec3(*med_box_nm[k]) * unit.nanometer for k in range(3)]
    )
    sim_pol.context.setPositions(pol_pos_q)
    LocalEnergyMinimizer.minimize(
        sim_pol.context,
        tolerance=10.0 * unit.kilojoule_per_mole / unit.nanometer,
        maxIterations=pol_iters,
    )
    med_pol_nm = (
        sim_pol.context.getState(getPositions=True, enforcePeriodicBox=False)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer)
    )
    del sim_pol, sys_pol

    # Measure CA displacement from thermal polish (<0.1 A expected)
    med_raw_A = med_raw_nm * 10.0
    med_pol_A = med_pol_nm * 10.0
    r_m_raw, t_m_raw = kabsch_transform(med_raw_A[idx_top_start], ref_start_grv)
    r_m_pol, t_m_pol = kabsch_transform(med_pol_A[idx_top_start], ref_start_grv)
    pep_pol_al = med_pol_A[pep_ca_idx] @ r_m_pol.T + t_m_pol
    pep_raw_al = med_raw_A[pep_ca_idx] @ r_m_raw.T + t_m_raw
    polish_ca_shift = float(np.sqrt(np.mean(np.sum((pep_pol_al - pep_raw_al) ** 2, axis=1))))
    if polish_ca_shift >= 1.5:
        raise RuntimeError(f"Post-MD polish shifted peptide CA by {polish_ca_shift:.2f}A")
    med_pos_startframe_nm = (med_pol_A @ r_m_pol.T + t_m_pol) / 10.0

    # Cluster high-occupancy hydration sites around peptide over frames [half..n_frames-1]
    n_half_frames = n_frames - half
    hydration_sites: list[dict[str, Any]] = []
    if len(wat_obs_coords_startframe) >= 2:
        pts = np.asarray(wat_obs_coords_startframe, dtype=np.float64)
        frms = np.asarray(wat_obs_frames, dtype=int)
        sq = squareform(pdist(pts))
        sq[frms[:, None] == frms[None, :]] = 999.0
        np.fill_diagonal(sq, 0.0)
        z_link = linkage(squareform(sq), method="average")
        labels = fcluster(z_link, t=1.5, criterion="distance")

        med_pep_h_A = med_pos_startframe_nm[pep_heavy_idx] * 10.0
        med_mhc_h_A = med_pos_startframe_nm[mhc_heavy_idx] * 10.0

        for cid in sorted(set(labels)):
            mask = labels == cid
            c_pts = pts[mask]
            c_frms = set(frms[mask].tolist())
            occ = len(c_frms) / float(n_half_frames)
            if occ < 0.40:
                continue
            center = c_pts.mean(axis=0)
            rmsf_w = float(np.sqrt(np.mean(np.sum((c_pts - center) ** 2, axis=1))))
            d_pep = float(np.min(np.linalg.norm(med_pep_h_A - center[None, :], axis=1)))
            d_mhc = float(np.min(np.linalg.norm(med_mhc_h_A - center[None, :], axis=1)))
            bridges = (d_pep <= 3.8) and (d_mhc <= 3.8)
            center_cryst = center @ r_sc.T + t_sc
            dist_cryst_bridge = (
                round(
                    float(np.min(np.linalg.norm(cryst_bridges - center_cryst[None, :], axis=1))),
                    3,
                )
                if len(cryst_bridges) > 0
                else None
            )
            hydration_sites.append(
                {
                    "site_id": len(hydration_sites) + 1,
                    "occupancy": round(occ, 3),
                    "n_frames": len(c_frms),
                    "center_A": [round(float(x), 3) for x in center],
                    "rmsf_A": round(rmsf_w, 3),
                    "min_dist_pep_A": round(d_pep, 3),
                    "min_dist_mhc_A": round(d_mhc, 3),
                    "is_bridging_pep_mhc": bridges,
                    "dist_to_nearest_9X7U_crystal_bridge_A": dist_cryst_bridge,
                }
            )
    hydration_sites.sort(key=lambda x: (-x["occupancy"], x["min_dist_pep_A"]))

    recall_1p0 = recall_1p5 = 0.0
    if len(cryst_bridges) > 0 and len(hydration_sites) > 0:
        site_cryst = np.array([np.array(s["center_A"]) @ r_sc.T + t_sc for s in hydration_sites])
        d_cw = np.min(
            np.linalg.norm(cryst_bridges[:, None, :] - site_cryst[None, :, :], axis=2), axis=1
        )
        recall_1p0 = float(np.mean(d_cw <= 1.0))
        recall_1p5 = float(np.mean(d_cw <= 1.5))

    post_clash_2p0, post_min_dist = write_dry_and_hydrated_cif(
        top4,
        med_pos_startframe_nm,
        med_box_nm,
        raw_cif_str,
        hydration_sites,
        Path(j["out_dry_cif"]),
        Path(j["out_hydrated_cif"]),
    )
    if post_min_dist >= 4.5:
        raise RuntimeError(
            f"Post-MD Chain C detached from MHC (min_dist={post_min_dist:.2f}A)"
        )

    if save_xtc:
        sub_top = top_md.subset(solute_heavy_idx)
        xyz_sub = np.stack(
            [frames_pos_nm[i][solute_heavy_idx] for i in range(n_frames)], axis=0
        ).astype(np.float32)
        traj = mdtraj.Trajectory(xyz=xyz_sub, topology=sub_top)
        Path(save_xtc).parent.mkdir(parents=True, exist_ok=True)
        traj.save_xtc(save_xtc)

    thermo_rows = [ln for ln in rep_state.read_text().splitlines() if ln and not ln.startswith("#")]
    mean_temp_k = mean_dens = None
    if thermo_rows:
        parts = [r.split(",") for r in thermo_rows]
        mean_temp_k = round(float(np.mean([float(p[3]) for p in parts])), 2)
        mean_dens = round(float(np.mean([float(p[4]) for p in parts])), 4)

    summary = {
        "medoid_id": j["medoid_id"],
        "tool": j["tool"],
        "target_id": j["target_id"],
        "platform": plat_name,
        "solvated_atoms": int(modeller.topology.getNumAtoms()),
        "disulfide_bonds": int(n_ss),
        "prod_ns": n_ns,
        "prod_timestep_fs": 4.0,
        "hmr_amu": 3.0,
        "gcmc_sphere_radius_A": 10.0,
        "gcmc_uvt1_moves": 2500,
        "gcmc_uvt2_moves": 2500,
        "n_frames": n_frames,
        "medoid_frame_idx": medoid_frame_idx,
        "medoid_time_ns": round((medoid_frame_idx + 1) * 0.02, 2),
        "polish_pep_ca_shift_A": round(polish_ca_shift, 4),
        "post_md_clashes_2p0": post_clash_2p0,
        "post_md_min_inter_dist_A": round(post_min_dist, 4),
        "gcmc_equil_sec": round(t_gcmc_elapsed, 2),
        "prod_md_sec": round(t_prod_elapsed, 2),
        "total_sec": round(time.perf_counter() - t_total_start, 2),
        "uvt1_final_n_waters": uvt1_n_trace[-1],
        "uvt1_acceptance": round(uvt1_acc, 4),
        "uvt1_n_trace": uvt1_n_trace,
        "uvt2_final_n_waters": uvt2_n_trace[-1],
        "uvt2_acceptance": round(uvt2_acc, 4),
        "uvt2_n_trace": uvt2_n_trace,
        "mean_temp_k": mean_temp_k,
        "mean_density_g_ml": mean_dens,
        "pep_ca_rmsd_vs_start_initial": rmsd_vs_start_ts[0],
        "pep_ca_rmsd_vs_start_final": rmsd_vs_start_ts[-1],
        "pep_ca_rmsd_vs_start_medoid": rmsd_vs_start_ts[medoid_frame_idx],
        "pep_ca_rmsd_vs_crystal_initial": rmsd_vs_crystal_ts[0],
        "pep_ca_rmsd_vs_crystal_final": rmsd_vs_crystal_ts[-1],
        "pep_ca_rmsd_vs_crystal_medoid": rmsd_vs_crystal_ts[medoid_frame_idx],
        "rmsd_vs_start_timeseries_A": rmsd_vs_start_ts,
        "rmsd_vs_crystal_timeseries_A": rmsd_vs_crystal_ts,
        "pep_ca_rmsf_2p5_5ns_A": [round(float(x), 3) for x in pep_rmsf],
        "n_hydration_sites_ge40pct": len(hydration_sites),
        "n_bridging_sites_ge40pct": sum(1 for s in hydration_sites if s["is_bridging_pep_mhc"]),
        "n_crystal_bridges_ref": int(len(cryst_bridges)),
        "crystal_bridge_recall_1p0A": round(recall_1p0, 3),
        "crystal_bridge_recall_1p5A": round(recall_1p5, 3),
        "hydration_sites": hydration_sites,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
