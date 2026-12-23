"""STCRDab/TCR3d dock-atlas builder for contrastive TCR scaffold design.

Pure-Python/stdlib-importable by design: optional dependencies (`numpy`, `gemmi`,
`urllib.request`) are imported lazily inside functions and pure-Python fallbacks
handle mmCIF/PDB I/O, Horn-quaternion Kabsch superposition, docking geometry, and
germline scoring so local runs and tests work without heavy packages installed.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import logging
import math
import re
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from tdesi.pipelines.schemas import (
    CHAIN_B2M,
    CHAIN_HLA_HEAVY,
    CHAIN_PEPTIDE,
    CHAIN_TCR_ALPHA,
    CHAIN_TCR_BETA,
    DOCK_ATLAS_COLUMNS,
    ConformerSpec,
    DesignManifest,
    GeometryGates,
    ScaffoldRecord,
    TargetDesignSpec,
    read_records_csv,
    resolve_conformer_path,
    write_records_csv,
)
from tdesi.reference import (
    CANONICAL_AMINO_ACIDS,
    TCRReference,
    load_reference,
)

logger = logging.getLogger(__name__)

STCRDAB_SUMMARY_URL = (
    "https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/stcrdab/summary?all=true"
)
RCSB_SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
RCSB_CIF_URL_TEMPLATE = "https://files.rcsb.org/download/{pdb_id}.cif"
RCSB_CIF_GZ_URL_TEMPLATE = "https://files.rcsb.org/download/{pdb_id}.cif.gz"
DEFAULT_HLA_A0201_HEAVY_SEQ = (
    "GSHSMRYFFTSVSRPGRGEPRFIAVGYVDDTQFVRFDSDAASQRMEPRAPWIEQEGPEYWDGETRKVKAHSQTHRVDL"
    "GTLRGYYNQSEAGSHTVQRMYGCDVGSDWRFLRGYHQYAYDGKDYIALKEDLRSWTAADMAAQTTKHKWEAAHVAEQLR"
    "AYLEGTCVEWLRRYLENGKETLQRTDAPKTHMTHHAVSDHEATLRCWALSFYPAEITLTWQRDGEDQTQDTELVETRPA"
    "GDGTFQKWAAVVVPSGQEQRYTCHVQHEGLPKPLTLRWE"
)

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
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "C",
    "PYL": "K",
    "SEP": "S",
    "TPO": "T",
    "PTR": "Y",
    "HSD": "H",
    "HSE": "H",
    "HSP": "H",
    "HIE": "H",
    "HID": "H",
    "HIP": "H",
    "CYX": "C",
}

AA1_TO_3: dict[str, str] = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
}

# HLA-A*02:01 α1/α2 groove helix and β-sheet floor residue ranges (1-indexed Chain A).
HLA_GROOVE_RANGE = range(1, 181)
HLA_ALPHA1_HELIX_RANGE = range(50, 87)
HLA_ALPHA2_HELIX_RANGE = range(140, 177)
HLA_FLOOR_RESIDUES: tuple[int, ...] = (
    *range(5, 13),
    *range(21, 29),
    *range(94, 104),
    *range(111, 119),
)

# Relative healthy human paired-repertoire V-gene usage / surface-expression priors in (0, 1].
# Derived qualitatively from public paired human TCR repertoire surveys (e.g., 10x/VDJdb/GLIPH).
V_ALPHA_EXPRESSION_PRIOR: dict[str, float] = {
    "TRAV12-2": 0.98,
    "TRAV12-1": 0.90,
    "TRAV13-1": 0.92,
    "TRAV21": 0.90,
    "TRAV19": 0.88,
    "TRAV14/DV4": 0.86,
    "TRAV26-1": 0.84,
    "TRAV26-2": 0.80,
    "TRAV29/DV5": 0.85,
    "TRAV38-2/DV8": 0.82,
    "TRAV8-1": 0.80,
    "TRAV9-2": 0.84,
    "TRAV17": 0.82,
    "TRAV1-2": 0.94,
    "TRAV2": 0.72,
    "TRAV3": 0.74,
    "TRAV4": 0.70,
    "TRAV5": 0.78,
    "TRAV6": 0.68,
    "TRAV8-2": 0.72,
    "TRAV8-3": 0.72,
    "TRAV8-4": 0.76,
    "TRAV8-6": 0.68,
    "TRAV10": 0.70,
    "TRAV12-3": 0.76,
    "TRAV13-2": 0.76,
    "TRAV16": 0.68,
    "TRAV20": 0.74,
    "TRAV22": 0.70,
    "TRAV23/DV6": 0.74,
    "TRAV24": 0.78,
    "TRAV25": 0.70,
    "TRAV27": 0.80,
    "TRAV30": 0.66,
    "TRAV34": 0.68,
    "TRAV35": 0.76,
    "TRAV36/DV7": 0.64,
    "TRAV38-1": 0.66,
    "TRAV39": 0.64,
    "TRAV40": 0.62,
    "TRAV41": 0.62,
}

V_BETA_EXPRESSION_PRIOR: dict[str, float] = {
    "TRBV20-1": 0.98,
    "TRBV28": 0.94,
    "TRBV6-5": 0.95,
    "TRBV19": 0.92,
    "TRBV27": 0.90,
    "TRBV7-9": 0.92,
    "TRBV7-2": 0.88,
    "TRBV5-1": 0.90,
    "TRBV12-3": 0.88,
    "TRBV12-4": 0.86,
    "TRBV4-1": 0.82,
    "TRBV4-2": 0.74,
    "TRBV4-3": 0.78,
    "TRBV6-1": 0.80,
    "TRBV6-2": 0.84,
    "TRBV6-4": 0.78,
    "TRBV6-6": 0.76,
    "TRBV9": 0.84,
    "TRBV10-3": 0.76,
    "TRBV11-2": 0.82,
    "TRBV13": 0.70,
    "TRBV14": 0.72,
    "TRBV15": 0.78,
    "TRBV18": 0.78,
    "TRBV2": 0.76,
    "TRBV3-1": 0.80,
    "TRBV5-4": 0.72,
    "TRBV5-5": 0.68,
    "TRBV5-6": 0.70,
    "TRBV7-3": 0.74,
    "TRBV7-6": 0.70,
    "TRBV7-8": 0.76,
    "TRBV24-1": 0.78,
    "TRBV25-1": 0.72,
    "TRBV29-1": 0.86,
    "TRBV30": 0.80,
}

# Frequently observed, well-expressing human Vα/Vβ pairs (including canonical A*02:01 motifs).
PREFERRED_V_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("TRAV12-2", "TRBV6-5"),
        ("TRAV12-2", "TRBV28"),
        ("TRAV12-2", "TRBV20-1"),
        ("TRAV12-2", "TRBV27"),
        ("TRAV12-1", "TRBV19"),
        ("TRAV12-1", "TRBV20-1"),
        ("TRAV12-1", "TRBV6-5"),
        ("TRAV21", "TRBV6-5"),
        ("TRAV21", "TRBV20-1"),
        ("TRAV13-1", "TRBV19"),
        ("TRAV13-1", "TRBV20-1"),
        ("TRAV14/DV4", "TRBV20-1"),
        ("TRAV19", "TRBV20-1"),
        ("TRAV26-1", "TRBV7-9"),
        ("TRAV26-2", "TRBV7-9"),
        ("TRAV29/DV5", "TRBV28"),
        ("TRAV38-2/DV8", "TRBV19"),
        ("TRAV9-2", "TRBV20-1"),
        ("TRAV17", "TRBV19"),
        ("TRAV27", "TRBV19"),
    }
)

_DEFAULT_V_PRIOR = 0.45
_DEFAULT_PAIR_BONUS = 0.08

_DV_ALIAS_RE = re.compile(r"^(TRAV\d+(?:-\d+)?)(?:/?DV\d+)$")
_ALLELE_SUFFIX_RE = re.compile(r"\*[\w-]+$")
_LEADING_ZERO_SEG_RE = re.compile(r"(?<=[A-Z-])0+(\d+)")
_HLA_A0201_RE = re.compile(r"A\s*\*?\s*0?2\s*:?\s*01", re.IGNORECASE)


@dataclass(frozen=True)
class AtomRecord:
    """Single atomic coordinate record."""

    name: str
    element: str
    resname: str
    seqid: int
    icode: str
    chain_id: str
    x: float
    y: float
    z: float
    occupancy: float = 1.0
    bfactor: float = 0.0
    altloc: str = ""
    group_pdb: str = "ATOM"

    @property
    def coords(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    @property
    def is_hydrogen(self) -> bool:
        elem = self.element.strip().upper()
        if elem:
            return elem in {"H", "D"}
        nm = self.name.strip().upper()
        return nm.startswith("H") or (len(nm) >= 2 and nm[0].isdigit() and nm[1] == "H")


@dataclass
class ResidueData:
    """Single polymer residue containing its atoms."""

    chain_id: str
    seqid: int
    icode: str
    resname: str
    aa: str
    atoms: list[AtomRecord]

    def find_atom(self, atom_name: str) -> AtomRecord | None:
        target = atom_name.strip().upper()
        for atom in self.atoms:
            if atom.name.strip().upper() == target:
                return atom
        return None

    def ca_coords(self) -> tuple[float, float, float] | None:
        atom = self.find_atom("CA")
        return atom.coords if atom is not None else None

    def heavy_atoms(self) -> list[AtomRecord]:
        return [a for a in self.atoms if not a.is_hydrogen]


@dataclass
class StructureData:
    """Minimal multi-chain biomolecular coordinate container."""

    name: str
    chains: dict[str, list[ResidueData]]

    def chain_sequence(self, chain_id: str) -> str:
        return "".join(r.aa for r in self.chains.get(chain_id, []))

    def chain_ca_map(self, chain_id: str) -> dict[int, tuple[float, float, float]]:
        out: dict[int, tuple[float, float, float]] = {}
        for res in self.chains.get(chain_id, []):
            ca = res.ca_coords()
            if ca is not None:
                out[res.seqid] = ca
        return out


@dataclass(frozen=True)
class StcrdabEntry:
    """Metadata row for an experimental human αβ TCR–HLA-A*02:01 complex."""

    pdb_id: str
    v_alpha: str = ""
    j_alpha: str = ""
    v_beta: str = ""
    j_beta: str = ""
    cdr3_alpha: str = ""
    cdr3_beta: str = ""
    peptide: str = ""
    hla_allele: str = "HLA-A*02:01"
    resolution: float | None = None
    alpha_chain: str = ""
    beta_chain: str = ""
    mhc_chain: str = ""
    b2m_chain: str = ""
    peptide_chain: str = ""
    source: str = "stcrdab"


@dataclass(frozen=True)
class DockingGeometry:
    """Canonical TCR-pMHC docking geometry metrics (TCR3d / Rudolph et al. convention)."""

    crossing_angle_deg: float
    incident_angle_deg: float
    canonical_polarity: bool
    va_side_dot: float
    vb_side_dot: float
    mhc_axis: tuple[float, float, float]
    tcr_axis: tuple[float, float, float]
    groove_normal: tuple[float, float, float]
    tcr_com_x_A: float = 0.0
    tcr_com_z_A: float = 24.0


@dataclass(frozen=True)
class GermlineFitScore:
    """Germline CDR1/CDR2 (non-CDR3) peptide-compatibility and composite ranking score."""

    germline_pep_clashes: int
    germline_pep_contacts: int
    expression_prior: float
    angle_penalty: float
    incident_penalty: float
    germline_score: float


# ---------------------------------------------------------------------------
# Pure-Python 3D vector & Horn-quaternion Kabsch alignment helpers
# ---------------------------------------------------------------------------

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


def _v_add(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _v_sub(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _v_scale(a: Sequence[float], s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _v_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _v_cross(a: Sequence[float], b: Sequence[float]) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _v_norm(a: Sequence[float]) -> float:
    return math.sqrt(_v_dot(a, a))


def _v_unit(a: Sequence[float], fallback: Vec3 = (1.0, 0.0, 0.0)) -> Vec3:
    length = _v_norm(a)
    if length < 1e-12:
        return fallback
    return (a[0] / length, a[1] / length, a[2] / length)


def _v_mean(points: Sequence[Sequence[float]]) -> Vec3:
    if not points:
        raise ValueError("Cannot compute mean of empty coordinate list.")
    n = float(len(points))
    return (
        sum(p[0] for p in points) / n,
        sum(p[1] for p in points) / n,
        sum(p[2] for p in points) / n,
    )


def _mat3_vec(mat: Sequence[Sequence[float]], v: Sequence[float]) -> Vec3:
    return (
        mat[0][0] * v[0] + mat[0][1] * v[1] + mat[0][2] * v[2],
        mat[1][0] * v[0] + mat[1][1] * v[1] + mat[1][2] * v[2],
        mat[2][0] * v[0] + mat[2][1] * v[1] + mat[2][2] * v[2],
    )


def _jacobi_eigen_symmetric(matrix: list[list[float]], max_iter: int = 100) -> tuple[
    list[float], list[list[float]]
]:
    """Compute eigenvalues and eigenvectors of a small symmetric matrix via Jacobi rotations."""
    n = len(matrix)
    a = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_iter):
        p, q = 0, 1
        max_off = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                val = abs(a[i][j])
                if val > max_off:
                    max_off = val
                    p, q = i, j
        if max_off < 1e-13:
            break

        app = a[p][p]
        aqq = a[q][q]
        apq = a[p][q]
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c

        for i in range(n):
            if i in (p, q):
                continue
            aip = a[i][p]
            aiq = a[i][q]
            a[i][p] = a[p][i] = c * aip - s * aiq
            a[i][q] = a[q][i] = s * aip + c * aiq

        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0

        for i in range(n):
            vip = v[i][p]
            viq = v[i][q]
            v[i][p] = c * vip - s * viq
            v[i][q] = s * vip + c * viq

    eigenvalues = [a[i][i] for i in range(n)]
    return eigenvalues, v


def _principal_axis(points: Sequence[Sequence[float]]) -> Vec3:
    """Return unit vector along the largest-variance principal axis of 3D points."""
    mu = _v_mean(points)
    cov = [[0.0, 0.0, 0.0] for _ in range(3)]
    for p in points:
        d = _v_sub(p, mu)
        for i in range(3):
            for j in range(3):
                cov[i][j] += d[i] * d[j]
    eigvals, eigvecs = _jacobi_eigen_symmetric(cov)
    best = max(range(3), key=lambda k: eigvals[k])
    return _v_unit((eigvecs[0][best], eigvecs[1][best], eigvecs[2][best]))


def apply_transform(
    coords: Sequence[Sequence[float]],
    rotation: Sequence[Sequence[float]],
    translation: Sequence[float],
) -> list[Vec3]:
    """Apply rigid transform ``p' = R @ p + t`` to a sequence of 3D coordinates."""
    return [_v_add(_mat3_vec(rotation, p), translation) for p in coords]


def kabsch_align(
    mobile_coords: Sequence[Sequence[float]],
    target_coords: Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[float], float]:
    """Compute optimal proper rigid superposition aligning ``mobile_coords`` onto ``target_coords``.

    Uses Horn's closed-form unit-quaternion method solved with a 4x4 symmetric
    Jacobi eigensolver, guaranteeing ``det(R) == +1`` (no improper reflections)
    without requiring NumPy. Returns ``(rotation_3x3, translation_3, rmsd)`` such
    that ``p_aligned = R @ p_mobile + t``.
    """
    n = len(mobile_coords)
    if n != len(target_coords):
        raise ValueError(
            f"Coordinate count mismatch: mobile={n}, target={len(target_coords)}."
        )
    if n < 3:
        raise ValueError(f"kabsch_align requires at least 3 paired coordinates, got {n}.")

    c_mob = _v_mean(mobile_coords)
    c_tgt = _v_mean(target_coords)

    # Cross-covariance matrix S = sum_k (p_mob_k - c_mob) (p_tgt_k - c_tgt)^T
    sxx = sxy = sxz = syx = syy = syz = szx = szy = szz = 0.0
    for pm, pt in zip(mobile_coords, target_coords, strict=True):
        mx, my, mz = pm[0] - c_mob[0], pm[1] - c_mob[1], pm[2] - c_mob[2]
        tx, ty, tz = pt[0] - c_tgt[0], pt[1] - c_tgt[1], pt[2] - c_tgt[2]
        sxx += mx * tx
        sxy += mx * ty
        sxz += mx * tz
        syx += my * tx
        syy += my * ty
        syz += my * tz
        szx += mz * tx
        szy += mz * ty
        szz += mz * tz

    # Horn's symmetric 4x4 matrix K whose maximum eigenvector is optimal unit quaternion (w,x,y,z).
    k_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ]
    eigvals, eigvecs = _jacobi_eigen_symmetric(k_mat)
    best = max(range(4), key=lambda idx: eigvals[idx])
    qw = eigvecs[0][best]
    qx = eigvecs[1][best]
    qy = eigvecs[2][best]
    qz = eigvecs[3][best]
    qnorm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if qnorm < 1e-12:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    else:
        qw, qx, qy, qz = qw / qnorm, qx / qnorm, qy / qnorm, qz / qnorm

    rotation = [
        [
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qz * qw),
            2.0 * (qx * qz + qy * qw),
        ],
        [
            2.0 * (qx * qy + qz * qw),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qx * qw),
        ],
        [
            2.0 * (qx * qz - qy * qw),
            2.0 * (qy * qz + qx * qw),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ],
    ]
    rc = _mat3_vec(rotation, c_mob)
    translation = [c_tgt[0] - rc[0], c_tgt[1] - rc[1], c_tgt[2] - rc[2]]

    sq_err = 0.0
    for pm, pt in zip(mobile_coords, target_coords, strict=True):
        aligned = _v_add(_mat3_vec(rotation, pm), translation)
        dx = aligned[0] - pt[0]
        dy = aligned[1] - pt[1]
        dz = aligned[2] - pt[2]
        sq_err += dx * dx + dy * dy + dz * dz
    rmsd = math.sqrt(sq_err / n)
    return rotation, translation, rmsd


def _transform_residues(
    residues: Sequence[ResidueData],
    rotation: Sequence[Sequence[float]],
    translation: Sequence[float],
    new_chain_id: str,
    *,
    renumber_from: int = 1,
    resname_overrides: dict[int, str] | None = None,
) -> list[ResidueData]:
    out: list[ResidueData] = []
    for idx, res in enumerate(residues, start=renumber_from):
        override = resname_overrides.get(idx) if resname_overrides else None
        new_resname = override if override is not None else res.resname
        new_aa = AA3_TO_1.get(new_resname.upper(), res.aa)
        atoms: list[AtomRecord] = []
        for atom in res.atoms:
            if override == "ALA" and atom.name.strip().upper() not in {"N", "CA", "C", "O", "CB"}:
                continue
            nx, ny, nz = _v_add(_mat3_vec(rotation, atom.coords), translation)
            atoms.append(
                AtomRecord(
                    name=atom.name,
                    element=atom.element,
                    resname=new_resname,
                    seqid=idx,
                    icode="",
                    chain_id=new_chain_id,
                    x=nx,
                    y=ny,
                    z=nz,
                    occupancy=atom.occupancy,
                    bfactor=atom.bfactor,
                    altloc="",
                    group_pdb=atom.group_pdb,
                )
            )
        out.append(
            ResidueData(
                chain_id=new_chain_id,
                seqid=idx,
                icode="",
                resname=new_resname,
                aa=new_aa,
                atoms=atoms,
            )
        )
    return out


# ---------------------------------------------------------------------------
# TCRAFT germline mapping, sequence-based TCR extraction, & expression priors
# ---------------------------------------------------------------------------


def normalize_imgt_gene(raw_gene: str | None) -> str:
    """Normalize an IMGT TCR V/J gene name by stripping allele suffixes and formatting noise."""
    if not raw_gene:
        return ""
    gene = str(raw_gene).strip().upper()
    gene = re.sub(r"^(?:HUMAN|HOMO\s+SAPIENS|IMGT)[_:\s-]+", "", gene)
    gene = _ALLELE_SUFFIX_RE.sub("", gene)
    gene = gene.replace("_", "-").replace(" ", "")
    # Canonicalize TRAV14DV4 -> TRAV14/DV4 when slash is omitted.
    dv_match = re.match(r"^(TRAV\d+(?:-\d+)?)(DV\d+)$", gene)
    if dv_match:
        gene = f"{dv_match.group(1)}/{dv_match.group(2)}"
    # Strip redundant leading zeros in gene/subgroup numbers (e.g., TRAJ04 -> TRAJ4).
    gene = _LEADING_ZERO_SEG_RE.sub(r"\1", gene)
    return gene


def map_to_tcraft_gene(
    raw_gene: str | None,
    gene_type: Literal["trav", "traj", "trbv", "trbj"],
    ref: TCRReference | None = None,
) -> str | None:
    """Map an IMGT gene symbol (with optional allele suffix) to a valid TCRAFT gene name."""
    norm = normalize_imgt_gene(raw_gene)
    if not norm:
        return None
    reference = ref or load_reference()
    gene_map = getattr(reference, gene_type)

    if norm in gene_map:
        return norm

    # Handle TRAVxx <-> TRAVxx/DVyy aliases unambiguously.
    dv_match = _DV_ALIAS_RE.match(norm)
    if dv_match and dv_match.group(1) in gene_map:
        return dv_match.group(1)

    prefix_matches = [g for g in gene_map if g.startswith(f"{norm}/DV")]
    if len(prefix_matches) == 1:
        return prefix_matches[0]

    # Handle common ambiguous gene-pair annotations like "TRBV12-3/12-4" -> check exact members.
    if "/" in norm and "DV" not in norm:
        family_match = re.match(r"^([A-Z]+\d+)-(\d+)/(\d+)$", norm)
        if family_match:
            base, first, second = family_match.groups()
            for num in (first, second):
                cand = f"{base}-{num}"
                if cand in gene_map:
                    return cand
        for part in norm.split("/"):
            part_norm = normalize_imgt_gene(part)
            if part_norm in gene_map:
                return part_norm

    return None


def validate_cdr3_anchors(
    cdr3: str,
    chain: Literal["alpha", "beta"],
    v_gene: str,
    j_gene: str,
    ref: TCRReference | None = None,
) -> tuple[bool, str]:
    """Verify TCRAFT CDR3 length (10-18), canonical AAs, and conserved V/J anchor residues."""
    seq = cdr3.strip().upper()
    if not seq:
        return False, "empty_cdr3"

    invalid = sorted(set(seq) - CANONICAL_AMINO_ACIDS)
    if invalid:
        return False, f"non_canonical_aa:{''.join(invalid)}"

    reference = ref or load_reference()
    if not (reference.cdr3_min_length <= len(seq) <= reference.cdr3_max_length):
        return (
            False,
            f"length_out_of_range:{len(seq)}"
            f"[{reference.cdr3_min_length}-{reference.cdr3_max_length}]",
        )

    v_map = reference.trav if chain == "alpha" else reference.trbv
    j_map = reference.traj if chain == "alpha" else reference.trbj
    if v_gene not in v_map:
        return False, f"unknown_v_gene:{v_gene}"
    if j_gene not in j_map:
        return False, f"unknown_j_gene:{j_gene}"

    expected_v = reference.expected_v_anchor(chain, v_gene)
    if seq[0] != expected_v:
        return False, f"bad_v_anchor:{seq[0]}!={expected_v}"

    expected_j = reference.expected_j_anchor(chain, j_gene)
    if seq[-1] != expected_j:
        return False, f"bad_j_anchor:{seq[-1]}!={expected_j}"

    return True, "ok"


def _best_suffix_match_identity(
    query: str, target: str, window_tail: int = 32
) -> tuple[float, int]:
    """Find best ungapped sliding alignment of ``query`` inside ``target``; return (id, end_idx).

    ``end_idx`` is the 0-based inclusive index in ``target`` aligned to ``query[-1]``.
    """
    q_len = len(query)
    t_len = len(target)
    if q_len == 0 or t_len == 0:
        return 0.0, -1

    # Compare overlapping spans allowing N-terminal tags or minor truncations on the crystal chain.
    min_overlap = min(q_len, max(window_tail, int(0.60 * q_len)))
    best_id = -1.0
    best_end = -1
    for shift in range(-(q_len - min_overlap), t_len - min_overlap + 1):
        q_start = max(0, -shift)
        t_start = max(0, shift)
        overlap = min(q_len - q_start, t_len - t_start)
        if overlap < min_overlap:
            continue
        # Only score alignments where the C-terminal anchor position of query lies inside target.
        end_idx = shift + q_len - 1
        if not (0 <= end_idx < t_len):
            continue
        matches = 0
        for k in range(overlap):
            if query[q_start + k] == target[t_start + k]:
                matches += 1
        identity = matches / overlap
        if identity > best_id:
            best_id = identity
            best_end = end_idx
    return best_id, best_end


def _best_j_match(
    j_map: dict[str, str],
    chain_seq: str,
    cdr3_start_idx: int,
    min_len: int,
    max_len: int,
) -> tuple[str | None, int, float]:
    """Match a TCRAFT J segment C-terminal to ``cdr3_start_idx`` -> (j_gene, anchor_idx, id)."""
    lo = cdr3_start_idx + min_len - 1
    hi = min(len(chain_seq), cdr3_start_idx + max_len)
    if lo >= len(chain_seq):
        return None, -1, 0.0

    best_score = -1.0
    best_gene: str | None = None
    best_anchor_idx = -1
    for j_gene, j_seq in j_map.items():
        anchor = j_seq[0]
        j_len = len(j_seq)
        for pos in range(lo, hi):
            if chain_seq[pos] != anchor:
                continue
            avail = min(j_len, len(chain_seq) - pos)
            if avail < min(6, j_len):
                continue
            matches = sum(1 for k in range(avail) if chain_seq[pos + k] == j_seq[k])
            identity = matches / avail
            # Strongly favor exact FGXG/WGXG 4-mer conserved motif when present.
            motif_bonus = 0.0
            if avail >= 4 and chain_seq[pos + 1] == j_seq[1] and chain_seq[pos + 3] == j_seq[3]:
                motif_bonus = 0.05
            score = identity + motif_bonus
            if score > best_score:
                best_score = score
                best_gene = j_gene
                best_anchor_idx = pos
    return best_gene, best_anchor_idx, max(0.0, best_score - (0.05 if best_score > 1.0 else 0.0))


def extract_tcr_cdr3_and_genes(
    chain_seq: str,
    chain: Literal["alpha", "beta"],
    ref: TCRReference | None = None,
    *,
    metadata_v: str | None = None,
    metadata_j: str | None = None,
    metadata_cdr3: str | None = None,
    min_v_identity: float = 0.70,
    min_j_identity: float = 0.65,
) -> dict[str, Any] | None:
    """Identify TCRAFT V/J germline genes, CDR3 sequence, and residue span for one TCR chain.

    Accepts optional STCRDab/IMGT metadata hints (`metadata_v`, `metadata_j`,
    `metadata_cdr3`) and falls back to sequence-based alignment against
    `TCRReference` when metadata is missing or incomplete. Returns
    0-based inclusive `(cdr3_start_idx, cdr3_end_idx)` indices into `chain_seq`,
    or `None` if no valid TCRAFT germline/CDR3 mapping exists.
    """
    seq = chain_seq.strip().upper()
    if not seq:
        return None
    reference = ref or load_reference()
    v_type: Literal["trav", "trbv"] = "trav" if chain == "alpha" else "trbv"
    j_type: Literal["traj", "trbj"] = "traj" if chain == "alpha" else "trbj"
    v_map = reference.trav if chain == "alpha" else reference.trbv
    j_map = reference.traj if chain == "alpha" else reference.trbj

    v_gene = map_to_tcraft_gene(metadata_v, v_type, reference) if metadata_v else None
    j_gene = map_to_tcraft_gene(metadata_j, j_type, reference) if metadata_j else None
    cdr3 = metadata_cdr3.strip().upper() if metadata_cdr3 else ""

    v_id = 0.0
    j_id = 0.0
    cdr3_start = -1
    cdr3_end = -1

    # Fast path when metadata already supplies V/J/CDR3: validate strictly and locate span.
    if v_gene and j_gene and cdr3:
        ok, _ = validate_cdr3_anchors(cdr3, chain, v_gene, j_gene, reference)
        if not ok:
            return None
        idx = seq.find(cdr3)
        if idx >= 0:
            cdr3_start = idx
            cdr3_end = idx + len(cdr3) - 1
            v_seq = v_map[v_gene]
            j_seq = j_map[j_gene]
            v_prefix = seq[: cdr3_start + 1]
            v_overlap = min(len(v_prefix), len(v_seq))
            min_v_overlap = min(len(v_seq), max(32, int(0.60 * len(v_seq))))
            if v_overlap >= min_v_overlap:
                v_matches = sum(1 for k in range(1, v_overlap + 1) if v_prefix[-k] == v_seq[-k])
                v_id = v_matches / v_overlap
            else:
                v_id = 0.0
            j_suffix = seq[cdr3_end:]
            j_overlap = min(len(j_suffix), len(j_seq))
            if j_overlap >= min(6, len(j_seq)):
                j_matches = sum(1 for k in range(j_overlap) if j_suffix[k] == j_seq[k])
                j_id = j_matches / j_overlap
            else:
                j_id = 0.0
            if v_id >= min_v_identity and j_id >= min_j_identity:
                v_end_pos = cdr3_start
                j_end_pos = min(len(seq) - 1, cdr3_end + len(j_seq) - 1)
                return {
                    "v_gene": v_gene,
                    "j_gene": j_gene,
                    "cdr3": cdr3,
                    "cdr3_start_idx": cdr3_start,
                    "cdr3_end_idx": cdr3_end,
                    "v_domain_end_idx": j_end_pos,
                    "v_end_idx": v_end_pos,
                    "v_identity": round(v_id, 4),
                    "j_identity": round(j_id, 4),
                    "anchor_ok": True,
                }

    # Sequence-based identification against TCRAFT V gene bank.
    if v_gene is not None:
        v_id, cdr3_start = _best_suffix_match_identity(v_map[v_gene], seq)
        if v_id < min_v_identity:
            v_gene = None
    if v_gene is None:
        best_v: str | None = None
        best_vid = -1.0
        best_vend = -1
        for cand_v, cand_seq in v_map.items():
            ident, end_idx = _best_suffix_match_identity(cand_seq, seq)
            if ident > best_vid:
                best_vid = ident
                best_v = cand_v
                best_vend = end_idx
        if best_v is None or best_vid < min_v_identity:
            return None
        v_gene = best_v
        v_id = best_vid
        cdr3_start = best_vend

    if cdr3_start < 0 or cdr3_start >= len(seq) or seq[cdr3_start] != "C":
        # Check +/-2 neighborhood for conserved Cys anchor in case of crystal numbering drift.
        c_pos = -1
        for delta in (0, -1, 1, -2, 2):
            pos = cdr3_start + delta
            if 0 <= pos < len(seq) and seq[pos] == "C":
                c_pos = pos
                break
        if c_pos < 0:
            return None
        cdr3_start = c_pos

    if j_gene is not None:
        j_cand_gene, j_anchor_idx, j_id = _best_j_match(
            {j_gene: j_map[j_gene]},
            seq,
            cdr3_start,
            reference.cdr3_min_length,
            reference.cdr3_max_length,
        )
        if j_cand_gene is None or j_id < min_j_identity:
            j_gene = None
        else:
            cdr3_end = j_anchor_idx
    if j_gene is None:
        j_cand_gene, j_anchor_idx, j_id = _best_j_match(
            j_map,
            seq,
            cdr3_start,
            reference.cdr3_min_length,
            reference.cdr3_max_length,
        )
        if j_cand_gene is None or j_id < min_j_identity:
            return None
        j_gene = j_cand_gene
        cdr3_end = j_anchor_idx

    derived_cdr3 = seq[cdr3_start : cdr3_end + 1]
    ok, _ = validate_cdr3_anchors(derived_cdr3, chain, v_gene, j_gene, reference)
    if not ok:
        return None

    j_end_pos = min(len(seq) - 1, cdr3_end + len(j_map[j_gene]) - 1)
    return {
        "v_gene": v_gene,
        "j_gene": j_gene,
        "cdr3": derived_cdr3,
        "cdr3_start_idx": cdr3_start,
        "cdr3_end_idx": cdr3_end,
        "v_domain_end_idx": j_end_pos,
        "v_end_idx": cdr3_start,
        "v_identity": round(v_id, 4),
        "j_identity": round(j_id, 4),
        "anchor_ok": True,
    }


def thread_tcr_to_wildtype_germline(
    residues: Sequence[ResidueData],
    chain: Literal["alpha", "beta"],
    v_gene: str,
    j_gene: str,
    cdr3_span: tuple[int, int],
    ref: TCRReference | None = None,
) -> tuple[list[ResidueData], int]:
    """Thread non-CDR3 V/J crystal residues onto exact TCRAFT wild-type germline amino acids.

    Right-aligns V-region positions ``0..cdr3_start_idx`` against the reference V gene
    (ending at the conserved ``C`` anchor) and left-aligns J-region positions
    ``cdr3_end_idx..len(residues)-1`` against the reference J gene (starting at the
    conserved ``F``/``W`` anchor). CDR3 interior residues ``(cdr3_start_idx+1)..(cdr3_end_idx-1)``
    are left untouched.

    At mutated non-CDR3 positions, ``resname`` (on both residue and atoms) is updated
    to the wild-type 3-letter code and incompatible side-chain atoms are pruned, keeping
    only ``{N, CA, C, O}`` for wild-type ``GLY`` or ``{N, CA, C, O, CB}`` for all other
    wild-type amino acids so PDBFixer/OpenMM can cleanly rebuild wild-type side chains.
    Returns ``(threaded_residues, n_mutated)``.
    """
    reference = ref or load_reference()
    if chain == "alpha":
        v_map = reference.trav
        j_map = reference.traj
    elif chain == "beta":
        v_map = reference.trbv
        j_map = reference.trbj
    else:
        raise ValueError(f"Unsupported TCR chain {chain!r}; expected 'alpha' or 'beta'.")

    if v_gene not in v_map:
        raise KeyError(f"Unknown TCRAFT V gene {v_gene!r} for chain {chain!r}.")
    if j_gene not in j_map:
        raise KeyError(f"Unknown TCRAFT J gene {j_gene!r} for chain {chain!r}.")

    v_seq = v_map[v_gene]
    j_seq = j_map[j_gene]
    cdr3_start_idx, cdr3_end_idx = cdr3_span

    threaded: list[ResidueData] = []
    n_mutated = 0
    for idx, res in enumerate(residues):
        wt_aa: str | None = None
        if 0 <= idx <= cdr3_start_idx:
            v_idx = len(v_seq) - 1 - (cdr3_start_idx - idx)
            if 0 <= v_idx < len(v_seq):
                wt_aa = v_seq[v_idx]
        elif idx >= cdr3_end_idx:
            j_idx = idx - cdr3_end_idx
            if 0 <= j_idx < len(j_seq):
                wt_aa = j_seq[j_idx]

        if wt_aa is not None and res.aa.upper() != wt_aa:
            wt_resname = AA1_TO_3[wt_aa]
            keep_atoms = {"N", "CA", "C", "O"} if wt_aa == "G" else {"N", "CA", "C", "O", "CB"}
            new_atoms = [
                AtomRecord(
                    name=atom.name,
                    element=atom.element,
                    resname=wt_resname,
                    seqid=atom.seqid,
                    icode=atom.icode,
                    chain_id=atom.chain_id,
                    x=atom.x,
                    y=atom.y,
                    z=atom.z,
                    occupancy=atom.occupancy,
                    bfactor=atom.bfactor,
                    altloc=atom.altloc,
                    group_pdb=atom.group_pdb,
                )
                for atom in res.atoms
                if atom.name.strip().upper() in keep_atoms
            ]
            threaded.append(
                ResidueData(
                    chain_id=res.chain_id,
                    seqid=res.seqid,
                    icode=res.icode,
                    resname=wt_resname,
                    aa=wt_aa,
                    atoms=new_atoms,
                )
            )
            n_mutated += 1
        else:
            threaded.append(
                ResidueData(
                    chain_id=res.chain_id,
                    seqid=res.seqid,
                    icode=res.icode,
                    resname=res.resname,
                    aa=res.aa,
                    atoms=list(res.atoms),
                )
            )
    return threaded, n_mutated


def score_v_pair_expression_prior(
    v_alpha: str,
    v_beta: str,
    *,
    ref: TCRReference | None = None,
) -> float:
    """Return a human healthy paired-repertoire Vα/Vβ expression prior weight in (0, 1]."""
    va_key = map_to_tcraft_gene(v_alpha, "trav", ref) if ref else normalize_imgt_gene(v_alpha)
    vb_key = map_to_tcraft_gene(v_beta, "trbv", ref) if ref else normalize_imgt_gene(v_beta)
    va_w = V_ALPHA_EXPRESSION_PRIOR.get(va_key or "", _DEFAULT_V_PRIOR)
    vb_w = V_BETA_EXPRESSION_PRIOR.get(vb_key or "", _DEFAULT_V_PRIOR)
    base = math.sqrt(va_w * vb_w)
    if (va_key, vb_key) in PREFERRED_V_PAIRS:
        base = min(1.0, base + _DEFAULT_PAIR_BONUS)
    return round(float(base), 4)


# ---------------------------------------------------------------------------
# STCRDab / TCR3d metadata fetching & RCSB PDB/mmCIF caching
# ---------------------------------------------------------------------------


def _normalize_allele(raw: str | None) -> str:
    return (raw or "").strip().upper().replace(" ", "")


def _is_hla_a0201_allele(raw_allele: str | None) -> bool:
    norm = _normalize_allele(raw_allele)
    if not norm:
        return False
    return bool(_HLA_A0201_RE.search(norm))


def _parse_opt_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.upper() in {"NA", "N/A", "NONE", ".", "?"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _pick_col(row: dict[str, str], candidates: Sequence[str]) -> str:
    lower_map = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
    for key in candidates:
        val = lower_map.get(key.lower())
        if val and val.upper() not in {"NA", "N/A", "NONE", ".", "?"}:
            return val
    return ""


def _parse_stcrdab_table_text(
    text: str,
    *,
    max_resolution: float = 3.5,
    peptide_length: int = 9,
    source: str = "stcrdab",
) -> list[StcrdabEntry]:
    """Parse STCRDab summary TSV or normalized CSV/JSON metadata into filtered entries."""
    stripped = text.strip()
    if not stripped:
        return []

    raw_rows: list[dict[str, str]]
    if stripped.startswith("[") or stripped.startswith("{"):
        payload = json.loads(stripped)
        items = payload if isinstance(payload, list) else payload.get("entries", [])
        raw_rows = [
            {str(k): "" if v is None else str(v) for k, v in item.items()} for item in items
        ]
    else:
        first_line = stripped.splitlines()[0]
        delimiter = "\t" if "\t" in first_line else ","
        reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
        raw_rows = list(reader)

    by_pdb: dict[str, StcrdabEntry] = {}
    for row in raw_rows:
        pdb_id = _pick_col(row, ("pdb", "pdb_id", "PDB", "entry_id")).upper()
        if len(pdb_id) < 4:
            continue
        pdb_id = pdb_id[:4]

        tcr_type = _pick_col(row, ("TCRtype", "tcr_type", "type")).lower()
        if tcr_type and ("gd" in tcr_type or "gamma" in tcr_type or "delta" in tcr_type):
            continue

        species = _pick_col(row, ("species", "organism", "TCRspecies")).lower()
        if species and "homo" not in species and "human" not in species:
            continue

        allele = _pick_col(row, ("MHCallele", "mhc_allele", "hla_allele", "allele", "mhc"))
        if allele and not _is_hla_a0201_allele(allele):
            continue

        peptide = _pick_col(row, ("peptide", "antigen_sequence", "pep_seq", "epitope")).upper()
        if peptide and (
            len(peptide) != peptide_length or not set(peptide) <= CANONICAL_AMINO_ACIDS
        ):
            continue

        resolution = _parse_opt_float(_pick_col(row, ("resolution", "res")))
        if resolution is not None and resolution > max_resolution:
            continue

        entry = StcrdabEntry(
            pdb_id=pdb_id,
            v_alpha=_pick_col(row, ("v_alpha", "Va", "trav", "alpha_v", "V_alpha")),
            j_alpha=_pick_col(row, ("j_alpha", "Ja", "traj", "alpha_j", "J_alpha")),
            v_beta=_pick_col(row, ("v_beta", "Vb", "trbv", "beta_v", "V_beta")),
            j_beta=_pick_col(row, ("j_beta", "Jb", "trbj", "beta_j", "J_beta")),
            cdr3_alpha=_pick_col(row, ("cdr3_alpha", "CDR3a", "cdr3a", "CDR3_alpha")).upper(),
            cdr3_beta=_pick_col(row, ("cdr3_beta", "CDR3b", "cdr3b", "CDR3_beta")).upper(),
            peptide=peptide,
            hla_allele=allele or "HLA-A*02:01",
            resolution=resolution,
            alpha_chain=_pick_col(row, ("Achain", "alpha_chain", "tcr_alpha_chain")),
            beta_chain=_pick_col(row, ("Bchain", "beta_chain", "tcr_beta_chain")),
            mhc_chain=_pick_col(row, ("MHCchain", "mhc_chain", "hla_chain")),
            b2m_chain=_pick_col(row, ("b2m_chain", "B2Mchain")),
            peptide_chain=_pick_col(row, ("antigen_chain", "pep_chain", "peptide_chain")),
            source=source,
        )

        prev = by_pdb.get(pdb_id)
        if prev is None:
            by_pdb[pdb_id] = entry
        else:
            prev_res = prev.resolution if prev.resolution is not None else 999.0
            cur_res = entry.resolution if entry.resolution is not None else 999.0
            if cur_res < prev_res:
                by_pdb[pdb_id] = entry

    entries = sorted(
        by_pdb.values(),
        key=lambda e: (e.resolution if e.resolution is not None else 99.0, e.pdb_id),
    )
    return entries


def _query_rcsb_hla_a0201_tcr_pdb_ids(
    *,
    hla_seq: str = DEFAULT_HLA_A0201_HEAVY_SEQ,
    max_resolution: float = 3.5,
    max_hits: int = 300,
    timeout_s: float = 30.0,
) -> list[str]:
    """Query RCSB Search API v2 for experimental human TCR-HLA-A*02:01 complexes."""
    import urllib.error
    import urllib.request

    query_payload = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "sequence",
                    "parameters": {
                        "evalue_cutoff": 1e-5,
                        "identity_cutoff": 0.95,
                        "sequence_type": "protein",
                        "value": hla_seq,
                    },
                },
                {
                    "type": "group",
                    "logical_operator": "or",
                    "nodes": [
                        {
                            "type": "terminal",
                            "service": "full_text",
                            "parameters": {"value": "T-cell receptor"},
                        },
                        {
                            "type": "terminal",
                            "service": "full_text",
                            "parameters": {"value": "T cell receptor"},
                        },
                        {
                            "type": "terminal",
                            "service": "full_text",
                            "parameters": {"value": "TCR"},
                        },
                    ],
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.resolution_combined",
                        "operator": "less_or_equal",
                        "value": max_resolution,
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_entry_info.polymer_entity_count_protein",
                        "operator": "greater_or_equal",
                        "value": 4,
                    },
                },
            ],
        },
        "request_options": {
            "paginate": {"start": 0, "rows": max_hits},
            "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}],
        },
        "return_type": "entry",
    }
    data = json.dumps(query_payload).encode("utf-8")
    req = urllib.request.Request(
        RCSB_SEARCH_URL,
        data=data,
        headers={"Content-Type": "application/json", "User-Agent": "tdesi/0.1"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8").strip()
            if not raw:
                return []
            result = json.loads(raw)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        logger.warning("RCSB TCR-HLA-A*02:01 query failed: %s", exc)
        return []
    return [str(item["identifier"]).upper() for item in result.get("result_set", [])]


def fetch_stcrdab_hla_a0201_metadata(
    cache_path: Path | str | None = None,
    *,
    offline_tsv: Path | str | None = None,
    max_resolution: float = 3.5,
    peptide_length: int = 9,
    allow_network: bool = True,
    allow_rcsb_fallback: bool = True,
    max_rcsb_hits: int = 300,
    hla_seq: str = DEFAULT_HLA_A0201_HEAVY_SEQ,
    timeout_s: float = 30.0,
) -> list[StcrdabEntry]:
    """Load or fetch experimental human αβ TCR–HLA-A*02:01 9-mer complex metadata.

    Checks ``offline_tsv`` first, then ``cache_path`` if it exists on disk. When
    ``allow_network`` is True and no local cache is available, downloads the
    STCRDab summary TSV and falls back to the RCSB PDB Search API v2 if STCRDab
    is unreachable or returns no matching rows.
    """
    if offline_tsv is not None:
        src = Path(offline_tsv)
        if not src.is_file():
            raise FileNotFoundError(f"Offline STCRDab metadata table not found: {src}")
        text = src.read_text(encoding="utf-8")
        return _parse_stcrdab_table_text(
            text,
            max_resolution=max_resolution,
            peptide_length=peptide_length,
            source="offline_table",
        )

    cache_file = Path(cache_path) if cache_path is not None else None
    if cache_file is not None and cache_file.is_file():
        text = cache_file.read_text(encoding="utf-8")
        return _parse_stcrdab_table_text(
            text,
            max_resolution=max_resolution,
            peptide_length=peptide_length,
            source="cache",
        )

    if not allow_network:
        logger.warning(
            "No offline STCRDab metadata found and allow_network=False (cache=%s).",
            cache_file,
        )
        return []

    import urllib.error
    import urllib.request

    try:
        req = urllib.request.Request(
            STCRDAB_SUMMARY_URL,
            headers={"User-Agent": "tdesi/0.1"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_text = resp.read().decode("utf-8", errors="replace")
        entries = _parse_stcrdab_table_text(
            raw_text,
            max_resolution=max_resolution,
            peptide_length=peptide_length,
            source="stcrdab",
        )
        if entries:
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(raw_text, encoding="utf-8")
            return entries
        logger.warning("STCRDab returned 0 matching HLA-A*02:01 %d-mer entries.", peptide_length)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        logger.warning("STCRDab fetch failed: %s", exc)

    if not allow_rcsb_fallback:
        return []

    pdb_ids = _query_rcsb_hla_a0201_tcr_pdb_ids(
        hla_seq=hla_seq,
        max_resolution=max_resolution,
        max_hits=max_rcsb_hits,
        timeout_s=timeout_s,
    )
    entries = [StcrdabEntry(pdb_id=pid, source="rcsb") for pid in pdb_ids]
    if entries and cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        payload = [{"pdb_id": e.pdb_id, "hla_allele": e.hla_allele} for e in entries]
        cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return entries


def download_pdb_cif(
    pdb_id: str,
    dest_dir: Path | str,
    *,
    overwrite: bool = False,
    offline_dir: Path | str | None = None,
    allow_network: bool = True,
    timeout_s: float = 30.0,
) -> Path | None:
    """Resolve or download an experimental PDB structure as mmCIF into ``dest_dir``.

    Checks ``offline_dir`` and ``dest_dir`` caches before fetching from RCSB.
    Supports ``.cif``, ``.cif.gz``, and ``.pdb`` files when supplied offline.
    """
    pid_upper = pdb_id.strip().upper()[:4]
    pid_lower = pid_upper.lower()
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_cif = out_dir / f"{pid_upper}.cif"

    if offline_dir is not None:
        off = Path(offline_dir)
        for cand_name in (
            f"{pid_upper}.cif",
            f"{pid_lower}.cif",
            f"{pid_upper}.cif.gz",
            f"{pid_lower}.cif.gz",
            f"{pid_upper}.pdb",
            f"{pid_lower}.pdb",
        ):
            cand = off / cand_name
            if cand.is_file():
                if cand.suffix == ".gz":
                    with gzip.open(cand, "rb") as gz:
                        cached_cif.write_bytes(gz.read())
                    return cached_cif
                return cand

    if cached_cif.is_file() and not overwrite:
        return cached_cif

    if not allow_network:
        return None

    import urllib.error
    import urllib.request

    for url, is_gz in (
        (RCSB_CIF_GZ_URL_TEMPLATE.format(pdb_id=pid_upper), True),
        (RCSB_CIF_URL_TEMPLATE.format(pdb_id=pid_upper), False),
    ):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "tdesi/0.1"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read()
            payload = gzip.decompress(raw) if is_gz else raw
            with tempfile.NamedTemporaryFile(dir=out_dir, delete=False, suffix=".tmp") as tmp:
                tmp.write(payload)
                tmp_path = Path(tmp.name)
            tmp_path.replace(cached_cif)
            return cached_cif
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.debug("Download failed for %s (%s): %s", pid_upper, url, exc)

    logger.warning("Failed to obtain mmCIF for PDB %s.", pid_upper)
    return None


# ---------------------------------------------------------------------------
# Structure I/O (lazy gemmi with stdlib mmCIF/PDB fallback)
# ---------------------------------------------------------------------------


def _parse_mmcif_stdlib(text: str, name: str = "structure") -> StructureData:
    """Pure-Python mmCIF ``_atom_site.`` parser preferring auth_asym_id/auth_seq_id."""
    lines = text.splitlines()
    n = len(lines)
    i = 0
    chains: dict[str, dict[tuple[int, str], ResidueData]] = {}
    first_model: str | None = None

    while i < n:
        line = lines[i].strip()
        if line != "loop_":
            i += 1
            continue
        i += 1
        cols: list[str] = []
        while i < n and lines[i].lstrip().startswith("_"):
            cols.append(lines[i].strip().split()[0])
            i += 1
        if not cols or not cols[0].startswith("_atom_site."):
            while i < n and not lines[i].lstrip().startswith(("loop_", "#", "data_")):
                i += 1
            continue

        col_idx = {c: idx for idx, c in enumerate(cols)}
        idx_group = col_idx.get("_atom_site.group_PDB")
        idx_atom = col_idx.get("_atom_site.label_atom_id", col_idx.get("_atom_site.auth_atom_id"))
        idx_elem = col_idx.get("_atom_site.type_symbol")
        idx_alt = col_idx.get("_atom_site.label_alt_id")
        idx_comp = col_idx.get("_atom_site.label_comp_id", col_idx.get("_atom_site.auth_comp_id"))
        idx_auth_asym = col_idx.get("_atom_site.auth_asym_id")
        idx_lbl_asym = col_idx.get("_atom_site.label_asym_id")
        idx_auth_seq = col_idx.get("_atom_site.auth_seq_id")
        idx_lbl_seq = col_idx.get("_atom_site.label_seq_id")
        idx_icode = col_idx.get("_atom_site.pdbx_PDB_ins_code")
        idx_x = col_idx.get("_atom_site.Cartn_x")
        idx_y = col_idx.get("_atom_site.Cartn_y")
        idx_z = col_idx.get("_atom_site.Cartn_z")
        idx_occ = col_idx.get("_atom_site.occupancy")
        idx_bf = col_idx.get("_atom_site.B_iso_or_equiv")
        idx_model = col_idx.get("_atom_site.pdbx_PDB_model_num")

        required = (idx_atom, idx_comp, idx_x, idx_y, idx_z)
        if any(idx is None for idx in required):
            break

        seen_atoms: set[tuple[str, int, str, str]] = set()
        while i < n:
            raw = lines[i].strip()
            if not raw or raw.startswith("#"):
                break
            if raw.startswith(("loop_", "data_", "_")):
                break
            i += 1
            if idx_group == 0 and not raw.startswith("ATOM"):
                continue
            tokens = shlex.split(raw) if ("'" in raw or '"' in raw) else raw.split()
            if len(tokens) < len(cols):
                continue

            group = tokens[idx_group] if idx_group is not None else "ATOM"
            if group != "ATOM":
                continue

            if idx_model is not None:
                model_num = tokens[idx_model]
                if first_model is None:
                    first_model = model_num
                elif model_num != first_model:
                    continue

            alt = tokens[idx_alt] if idx_alt is not None else ""
            if alt not in {"", ".", "?", "A"}:
                continue

            chain_id = ""
            if idx_auth_asym is not None:
                chain_id = tokens[idx_auth_asym]
            if (not chain_id or chain_id in {".", "?"}) and idx_lbl_asym is not None:
                chain_id = tokens[idx_lbl_asym]
            if not chain_id or chain_id in {".", "?"}:
                chain_id = "A"

            seq_raw = ""
            if idx_auth_seq is not None:
                seq_raw = tokens[idx_auth_seq]
            if (not seq_raw or seq_raw in {".", "?"}) and idx_lbl_seq is not None:
                seq_raw = tokens[idx_lbl_seq]
            try:
                seqid = int(seq_raw)
            except ValueError:
                continue

            icode_raw = tokens[idx_icode] if idx_icode is not None else ""
            icode = "" if icode_raw in {"", ".", "?"} else icode_raw
            atom_name = tokens[idx_atom]  # type: ignore[index]
            dedup_key = (chain_id, seqid, icode, atom_name)
            if dedup_key in seen_atoms:
                continue
            seen_atoms.add(dedup_key)

            resname = tokens[idx_comp].upper()  # type: ignore[index]
            element = tokens[idx_elem].upper() if idx_elem is not None else atom_name[0].upper()
            if element in {".", "?"}:
                element = atom_name[0].upper()
            occ = _parse_opt_float(tokens[idx_occ]) if idx_occ is not None else 1.0
            bf = _parse_opt_float(tokens[idx_bf]) if idx_bf is not None else 0.0
            atom = AtomRecord(
                name=atom_name,
                element=element,
                resname=resname,
                seqid=seqid,
                icode=icode,
                chain_id=chain_id,
                x=float(tokens[idx_x]),  # type: ignore[index]
                y=float(tokens[idx_y]),  # type: ignore[index]
                z=float(tokens[idx_z]),  # type: ignore[index]
                occupancy=1.0 if occ is None else occ,
                bfactor=0.0 if bf is None else bf,
                altloc="",
                group_pdb=group,
            )
            ch_map = chains.setdefault(chain_id, {})
            rkey = (seqid, icode)
            if rkey not in ch_map:
                ch_map[rkey] = ResidueData(
                    chain_id=chain_id,
                    seqid=seqid,
                    icode=icode,
                    resname=resname,
                    aa=AA3_TO_1.get(resname, "X"),
                    atoms=[],
                )
            ch_map[rkey].atoms.append(atom)
        break

    final_chains = {cid: list(res_map.values()) for cid, res_map in chains.items()}
    return StructureData(name=name, chains=final_chains)


def _parse_pdb_stdlib(text: str, name: str = "structure") -> StructureData:
    """Pure-Python PDB ``ATOM`` parser reading first model and primary altloc only."""
    chains: dict[str, dict[tuple[int, str], ResidueData]] = {}
    seen_atoms: set[tuple[str, int, str, str]] = set()
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        if not line.startswith("ATOM  ") or len(line) < 54:
            continue
        alt = line[16].strip()
        if alt not in {"", "A"}:
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip().upper()
        chain_id = line[21].strip() or "A"
        try:
            seqid = int(line[22:26].strip())
        except ValueError:
            continue
        icode = line[26].strip()
        dedup_key = (chain_id, seqid, icode, atom_name)
        if dedup_key in seen_atoms:
            continue
        seen_atoms.add(dedup_key)

        x = float(line[30:38].strip())
        y = float(line[38:46].strip())
        z = float(line[46:54].strip())
        occ = _parse_opt_float(line[54:60]) if len(line) >= 60 else 1.0
        bf = _parse_opt_float(line[60:66]) if len(line) >= 66 else 0.0
        elem = line[76:78].strip().upper() if len(line) >= 78 else atom_name[0].upper()
        if not elem:
            elem = atom_name[0].upper()

        atom = AtomRecord(
            name=atom_name,
            element=elem,
            resname=resname,
            seqid=seqid,
            icode=icode,
            chain_id=chain_id,
            x=x,
            y=y,
            z=z,
            occupancy=1.0 if occ is None else occ,
            bfactor=0.0 if bf is None else bf,
            altloc="",
            group_pdb="ATOM",
        )
        ch_map = chains.setdefault(chain_id, {})
        rkey = (seqid, icode)
        if rkey not in ch_map:
            ch_map[rkey] = ResidueData(
                chain_id=chain_id,
                seqid=seqid,
                icode=icode,
                resname=resname,
                aa=AA3_TO_1.get(resname, "X"),
                atoms=[],
            )
        ch_map[rkey].atoms.append(atom)
    final_chains = {cid: list(res_map.values()) for cid, res_map in chains.items()}
    return StructureData(name=name, chains=final_chains)


def read_structure(
    path_or_text: Path | str,
    *,
    is_text: bool = False,
    fmt: str = "auto",
) -> StructureData:
    """Read an mmCIF or PDB structure using ``gemmi`` when available, else stdlib parser."""
    if is_text:
        text = str(path_or_text)
        name = "structure"
        detected = fmt.lower()
        if detected == "auto":
            detected = (
                "mmcif" if ("_atom_site." in text or text.lstrip().startswith("data_")) else "pdb"
            )
    else:
        path = Path(path_or_text)
        name = path.stem
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                text = fh.read()
            detected = "mmcif" if path.name.lower().endswith(".cif.gz") else "pdb"
        else:
            text = path.read_text(encoding="utf-8")
            detected = fmt.lower()
            if detected == "auto":
                detected = "mmcif" if path.suffix.lower() in {".cif", ".mmcif"} else "pdb"

    try:
        import gemmi  # type: ignore[import-not-found]
    except ImportError:
        gemmi = None

    if gemmi is not None:
        if detected in {"cif", "mmcif"}:
            doc = gemmi.cif.read_string(text)
            st = gemmi.make_structure_from_block(doc.sole_block())
        else:
            st = gemmi.read_pdb_string(text)
        model = st[0]
        chains: dict[str, list[ResidueData]] = {}
        for ch in model:
            poly = ch.get_polymer()
            residues: list[ResidueData] = []
            for res in poly:
                atoms: list[AtomRecord] = []
                seen: set[str] = set()
                for atom in res:
                    if atom.altloc not in ("\x00", " ", "A", ""):
                        continue
                    if atom.name in seen:
                        continue
                    seen.add(atom.name)
                    atoms.append(
                        AtomRecord(
                            name=atom.name,
                            element=atom.element.name.upper(),
                            resname=res.name.upper(),
                            seqid=int(res.seqid.num),
                            icode="" if res.seqid.icode in ("\x00", " ") else res.seqid.icode,
                            chain_id=ch.name,
                            x=float(atom.pos.x),
                            y=float(atom.pos.y),
                            z=float(atom.pos.z),
                            occupancy=float(atom.occ),
                            bfactor=float(atom.b_iso),
                            altloc="",
                            group_pdb="ATOM",
                        )
                    )
                if atoms:
                    info = gemmi.find_tabulated_residue(res.name)
                    aa = info.one_letter_code.upper() if info.one_letter_code else "X"
                    if aa == " ":
                        aa = AA3_TO_1.get(res.name.upper(), "X")
                    residues.append(
                        ResidueData(
                            chain_id=ch.name,
                            seqid=int(res.seqid.num),
                            icode="" if res.seqid.icode in ("\x00", " ") else res.seqid.icode,
                            resname=res.name.upper(),
                            aa=aa,
                            atoms=atoms,
                        )
                    )
            if residues:
                chains[ch.name] = residues
        return StructureData(name=name, chains=chains)

    if detected in {"cif", "mmcif"}:
        return _parse_mmcif_stdlib(text, name=name)
    return _parse_pdb_stdlib(text, name=name)


def format_mmcif(structure: StructureData) -> str:
    """Serialize a ``StructureData`` into clean canonical mmCIF text."""
    try:
        import gemmi  # type: ignore[import-not-found]
    except ImportError:
        gemmi = None

    if gemmi is not None:
        st = gemmi.Structure()
        st.name = structure.name or "tcr_pmhc"
        model = gemmi.Model("1")
        for chain_id, residues in structure.chains.items():
            if not residues:
                continue
            ch = gemmi.Chain(chain_id)
            for res in residues:
                gres = gemmi.Residue()
                gres.name = res.resname
                gres.seqid = gemmi.SeqId(str(res.seqid))
                gres.entity_type = gemmi.EntityType.Polymer
                for atom in res.atoms:
                    ga = gemmi.Atom()
                    ga.name = atom.name
                    ga.element = gemmi.Element(atom.element or atom.name[0])
                    ga.pos = gemmi.Position(atom.x, atom.y, atom.z)
                    ga.occ = atom.occupancy
                    ga.b_iso = atom.bfactor
                    gres.add_atom(ga)
                ch.add_residue(gres)
            model.add_chain(ch)
        st.add_model(model)
        st.setup_entities()
        return st.make_mmcif_document().as_string()

    entry_id = re.sub(r"[^A-Za-z0-9_]", "_", structure.name or "tcr_pmhc")
    chain_ids = [cid for cid, res in structure.chains.items() if res]
    lines: list[str] = [
        f"data_{entry_id}",
        f"_entry.id {entry_id}",
        "",
        "loop_",
        "_entity.id",
        "_entity.type",
    ]
    for idx, _ in enumerate(chain_ids, start=1):
        lines.append(f"{idx} polymer")

    lines.extend(
        [
            "",
            "loop_",
            "_entity_poly.entity_id",
            "_entity_poly.type",
            "_entity_poly.pdbx_strand_id",
            "_entity_poly.pdbx_seq_one_letter_code",
        ]
    )
    entity_id_by_chain: dict[str, int] = {}
    for idx, cid in enumerate(chain_ids, start=1):
        entity_id_by_chain[cid] = idx
        seq = structure.chain_sequence(cid) or "?"
        lines.append(f"{idx} polypeptide(L) {cid} {seq}")

    lines.extend(
        [
            "",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.id",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_entity_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.occupancy",
            "_atom_site.B_iso_or_equiv",
            "_atom_site.pdbx_formal_charge",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_asym_id",
            "_atom_site.pdbx_PDB_model_num",
        ]
    )
    atom_num = 1
    for cid in chain_ids:
        ent_id = entity_id_by_chain[cid]
        for res in structure.chains[cid]:
            for atom in res.atoms:
                elem = (atom.element or atom.name[0]).upper()
                lines.append(
                    f"ATOM {atom_num} {elem} {atom.name} . {res.resname} {cid} "
                    f"{ent_id} {res.seqid} ? {atom.x:.4f} {atom.y:.4f} {atom.z:.4f} "
                    f"{atom.occupancy:.2f} {atom.bfactor:.2f} ? {res.seqid} {cid} 1"
                )
                atom_num += 1
    lines.append("#")
    return "\n".join(lines) + "\n"


def write_mmcif(structure: StructureData, output_path: Path | str) -> Path:
    """Write ``StructureData`` to an mmCIF file, creating parent directories."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_mmcif(structure), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Chain identification, docking geometry, & germline fit scoring
# ---------------------------------------------------------------------------


def identify_complex_chains(
    structure: StructureData,
    entry: StcrdabEntry | None = None,
    ref: TCRReference | None = None,
) -> dict[str, str]:
    """Identify ``mhc_chain``, ``b2m_chain``, ``peptide_chain``, ``alpha_chain``, ``beta_chain``."""
    reference = ref or load_reference()
    chains = structure.chains
    used: set[str] = set()
    roles: dict[str, str] = {}

    if entry is not None:
        hint_map = (
            ("mhc_chain", entry.mhc_chain),
            ("b2m_chain", entry.b2m_chain),
            ("peptide_chain", entry.peptide_chain),
            ("alpha_chain", entry.alpha_chain),
            ("beta_chain", entry.beta_chain),
        )
        for role, cid in hint_map:
            if cid and cid in chains and cid not in used:
                roles[role] = cid
                used.add(cid)

    remaining = [(cid, structure.chain_sequence(cid)) for cid in chains if cid not in used]

    if "mhc_chain" not in roles:
        mhc_cands = [
            (cid, seq)
            for cid, seq in remaining
            if len(seq) >= 170 and ("GSHSM" in seq or "SHSMR" in seq or "RYFF" in seq)
        ]
        if mhc_cands:
            mhc_cands.sort(key=lambda item: abs(len(item[1]) - 275))
            roles["mhc_chain"] = mhc_cands[0][0]
            used.add(mhc_cands[0][0])

    if "b2m_chain" not in roles:
        b2m_cands = [
            (cid, s)
            for cid in chains
            if cid not in used
            for s in (structure.chain_sequence(cid),)
            if 90 <= len(s) <= 110 and ("IQRTP" in s or "QRTPK" in s or "SDLSF" in s)
        ]
        if b2m_cands:
            roles["b2m_chain"] = b2m_cands[0][0]
            used.add(b2m_cands[0][0])

    if "peptide_chain" not in roles:
        pep_cands = [
            (cid, structure.chain_sequence(cid))
            for cid in chains
            if cid not in used and 8 <= len(structure.chain_sequence(cid)) <= 12
        ]
        if entry is not None and entry.peptide:
            exact = [c for c in pep_cands if c[1] == entry.peptide]
            if exact:
                pep_cands = exact
        if pep_cands:
            pep_cands.sort(key=lambda item: abs(len(item[1]) - 9))
            roles["peptide_chain"] = pep_cands[0][0]
            used.add(pep_cands[0][0])

    # Match remaining TCR chains by best TCRAFT Vα vs Vβ sequence identity.
    if "alpha_chain" not in roles or "beta_chain" not in roles:
        tcr_cands: list[tuple[str, float, float]] = []
        for cid in chains:
            if cid in used:
                continue
            seq = structure.chain_sequence(cid)
            if len(seq) < 85:
                continue
            best_va = max(
                (_best_suffix_match_identity(v_seq, seq)[0] for v_seq in reference.trav.values()),
                default=0.0,
            )
            best_vb = max(
                (_best_suffix_match_identity(v_seq, seq)[0] for v_seq in reference.trbv.values()),
                default=0.0,
            )
            tcr_cands.append((cid, best_va, best_vb))

        if "alpha_chain" not in roles:
            alpha_opts = [c for c in tcr_cands if c[1] >= 0.65 and c[1] >= c[2]]
            if alpha_opts:
                alpha_opts.sort(key=lambda c: c[1], reverse=True)
                roles["alpha_chain"] = alpha_opts[0][0]
                used.add(alpha_opts[0][0])

        if "beta_chain" not in roles:
            beta_opts = [
                c for c in tcr_cands if c[0] not in used and c[2] >= 0.65 and c[2] >= c[1]
            ]
            if beta_opts:
                beta_opts.sort(key=lambda c: c[2], reverse=True)
                roles["beta_chain"] = beta_opts[0][0]
                used.add(beta_opts[0][0])

    return roles


def _find_v_domain_disulfide_midpoint(residues: Sequence[ResidueData]) -> Vec3 | None:
    """Locate the conserved intrachain Cys-Cys Cα midpoint (Rudolph/TCR3d V-domain anchor)."""
    cys_coords: list[Vec3] = []
    for res in residues:
        if res.aa != "C":
            continue
        ca = res.ca_coords()
        if ca is not None:
            cys_coords.append(ca)
    if len(cys_coords) < 2:
        return None
    # Select the Cys pair closest to canonical ~5.5-6.5 Å intrachain disulfide Cα separation.
    best_pair: tuple[Vec3, Vec3] | None = None
    best_err = 999.0
    for i in range(len(cys_coords)):
        for j in range(i + 1, len(cys_coords)):
            dist = _v_norm(_v_sub(cys_coords[j], cys_coords[i]))
            if 4.0 <= dist <= 8.5:
                err = abs(dist - 5.8)
                if err < best_err:
                    best_err = err
                    best_pair = (cys_coords[i], cys_coords[j])
    if best_pair is None:
        return None
    return _v_mean([best_pair[0], best_pair[1]])


def compute_docking_geometry(
    structure: StructureData,
    *,
    mhc_chain: str = CHAIN_HLA_HEAVY,
    peptide_chain: str = CHAIN_PEPTIDE,
    alpha_chain: str = CHAIN_TCR_ALPHA,
    beta_chain: str = CHAIN_TCR_BETA,
) -> DockingGeometry:
    """Compute canonical TCR3d/Rudolph TCR-pMHC crossing angle, incident angle, and polarity.

    Coordinate frame (verified on HLA-A*02:01):
      - ``mhc_axis`` (``+x``): α1/α2 groove principal axis oriented peptide N→C.
      - ``groove_normal`` (``+z``): perpendicular to the groove plane pointing floor→TCR.
      - ``cross_axis`` (``+y = +z × +x``): points from HLA α2 helix toward HLA α1 helix.

    In canonical TCR-pMHC polarity, ``Vα`` lies over HLA α2 / peptide N-term and
    ``Vβ`` lies over HLA α1 / peptide C-term, so ``Vα → Vβ`` points into the
    ``(+x, +y)`` quadrant with a crossing angle near ``+67.9°``.
    """
    mhc_cas = structure.chain_ca_map(mhc_chain)
    pep_cas = [
        ca for r in structure.chains.get(peptide_chain, []) if (ca := r.ca_coords()) is not None
    ]
    va_res = structure.chains.get(alpha_chain, [])
    vb_res = structure.chains.get(beta_chain, [])
    va_cas = [ca for r in va_res if (ca := r.ca_coords()) is not None]
    vb_cas = [ca for r in vb_res if (ca := r.ca_coords()) is not None]

    if len(va_cas) < 3 or len(vb_cas) < 3:
        raise ValueError("TCR alpha and beta chains must each have at least 3 Cα atoms.")

    alpha1_cas = [mhc_cas[i] for i in HLA_ALPHA1_HELIX_RANGE if i in mhc_cas]
    alpha2_cas = [mhc_cas[i] for i in HLA_ALPHA2_HELIX_RANGE if i in mhc_cas]
    floor_cas = [mhc_cas[i] for i in HLA_FLOOR_RESIDUES if i in mhc_cas]
    if len(alpha1_cas) < 5 or len(alpha2_cas) < 5:
        raise ValueError(
            f"MHC chain {mhc_chain!r} lacks α1 (50-86) or α2 (140-176) groove helix Cα atoms."
        )

    alpha1_com = _v_mean(alpha1_cas)
    alpha2_com = _v_mean(alpha2_cas)
    groove_com = _v_mean([*alpha1_cas, *alpha2_cas])
    va_com = _v_mean(va_cas)
    vb_com = _v_mean(vb_cas)
    tcr_com = _v_mean([*va_cas, *vb_cas])

    # MHC groove axis (+x): principal axis of α1+α2 helices oriented N->C along peptide.
    mhc_axis = _principal_axis([*alpha1_cas, *alpha2_cas])
    if len(pep_cas) >= 2:
        pep_dir = _v_sub(pep_cas[-1], pep_cas[0])
    elif len(alpha1_cas) >= 2:
        pep_dir = _v_sub(alpha1_cas[-1], alpha1_cas[0])
    else:
        pep_dir = (1.0, 0.0, 0.0)
    if _v_dot(mhc_axis, pep_dir) < 0.0:
        mhc_axis = _v_scale(mhc_axis, -1.0)

    # Groove upward normal (+z): floor -> TCR, orthogonalized to mhc_axis.
    floor_com = _v_mean(floor_cas) if floor_cas else groove_com
    up_hint = _v_sub(tcr_com, floor_com)
    if _v_norm(up_hint) < 1e-6:
        up_hint = _v_sub(groove_com, floor_com)
    proj = _v_dot(up_hint, mhc_axis)
    groove_normal = _v_unit(_v_sub(up_hint, _v_scale(mhc_axis, proj)), fallback=(0.0, 0.0, 1.0))

    # Right-handed cross-groove axis (+y = +z x +x), oriented toward HLA α1 helix.
    y_axis = _v_unit(_v_cross(groove_normal, mhc_axis), fallback=(0.0, 1.0, 0.0))
    if _v_dot(_v_sub(alpha1_com, alpha2_com), y_axis) < 0.0:
        groove_normal = _v_scale(groove_normal, -1.0)
        y_axis = _v_unit(_v_cross(groove_normal, mhc_axis), fallback=(0.0, 1.0, 0.0))

    # TCR axis: conserved Vα disulfide midpoint -> Vβ disulfide midpoint (fallback: Vα/Vβ COMs).
    va_anchor = _find_v_domain_disulfide_midpoint(va_res) or va_com
    vb_anchor = _find_v_domain_disulfide_midpoint(vb_res) or vb_com
    tcr_axis = _v_unit(_v_sub(vb_anchor, va_anchor), fallback=(1.0, 0.0, 0.0))

    # Crossing angle in (-180, 180]: angle of projected Vα->Vβ vector from peptide N->C toward α1.
    t_x = _v_dot(tcr_axis, mhc_axis)
    t_y = _v_dot(tcr_axis, y_axis)
    crossing_angle_deg = math.degrees(math.atan2(t_y, t_x))

    # Canonical polarity: Vα sits over α2 (-y), Vβ sits over α1 (+y).
    va_rel_y = _v_dot(_v_sub(va_com, groove_com), y_axis)
    vb_rel_y = _v_dot(_v_sub(vb_com, groove_com), y_axis)
    va_side_dot = -va_rel_y
    vb_side_dot = vb_rel_y
    canonical_polarity = (va_side_dot > 0.0) and (vb_side_dot > 0.0)

    # Incident angle: tilt of TCR pseudo-twofold axis (CDR -> C-end) vs groove_normal.
    all_tcr_cas = [*va_cas, *vb_cas]
    all_tcr_cas.sort(key=lambda pt: _v_dot(_v_sub(pt, groove_com), groove_normal))
    k = max(3, len(all_tcr_cas) // 4)
    interface_com = _v_mean(all_tcr_cas[:k])
    distal_com = _v_mean(all_tcr_cas[-k:])
    tcr_long_axis = _v_unit(_v_sub(distal_com, interface_com), fallback=groove_normal)
    cos_inc = max(-1.0, min(1.0, _v_dot(tcr_long_axis, groove_normal)))
    incident_angle_deg = math.degrees(math.acos(cos_inc))

    # TCR center-of-mass footprint along N->C groove axis (x) and above MHC floor (z).
    tcr_com_x_A = _v_dot(_v_sub(tcr_com, groove_com), mhc_axis)
    tcr_com_z_A = _v_dot(_v_sub(tcr_com, floor_com), groove_normal)

    return DockingGeometry(
        crossing_angle_deg=round(crossing_angle_deg, 3),
        incident_angle_deg=round(incident_angle_deg, 3),
        canonical_polarity=canonical_polarity,
        va_side_dot=round(va_side_dot, 3),
        vb_side_dot=round(vb_side_dot, 3),
        mhc_axis=mhc_axis,
        tcr_axis=tcr_axis,
        groove_normal=groove_normal,
        tcr_com_x_A=round(tcr_com_x_A, 3),
        tcr_com_z_A=round(tcr_com_z_A, 3),
    )


def passes_geometry_gates(
    crossing_angle_deg: float,
    incident_angle_deg: float,
    canonical_polarity: bool,
    gates: GeometryGates,
    *,
    tcr_com_x_A: float | None = None,
    tcr_com_z_A: float | None = None,
) -> bool:
    """Return True if TCR-pMHC docking geometry satisfies all canonical signaling gates."""
    if gates.require_canonical_polarity and not canonical_polarity:
        return False
    if not (gates.crossing_angle_min_deg <= crossing_angle_deg <= gates.crossing_angle_max_deg):
        return False
    if not (0.0 <= incident_angle_deg <= gates.incident_angle_max_deg):
        return False
    if tcr_com_x_A is not None and tcr_com_x_A < gates.tcr_com_x_min_A:
        return False
    return not (tcr_com_z_A is not None and tcr_com_z_A < gates.tcr_com_z_min_A)


_HYDROPHOBIC_RESNAMES: frozenset[str] = frozenset(
    {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO"}
)


def score_germline_fit(
    tcr_alpha_res: Sequence[ResidueData],
    tcr_beta_res: Sequence[ResidueData],
    peptide_res: Sequence[ResidueData],
    *,
    cdr3a_span: tuple[int, int] | None = None,
    cdr3b_span: tuple[int, int] | None = None,
    crossing_angle_deg: float = 50.0,
    incident_angle_deg: float = 0.0,
    canonical_polarity: bool = True,
    expression_prior: float = 0.5,
    gates: GeometryGates | None = None,
    clash_cutoff: float = 2.5,
    contact_cutoff: float = 4.5,
    tcr_com_x_A: float | None = None,
    mhc_res: Sequence[ResidueData] | None = None,
) -> GermlineFitScore:
    """Score germline CDR1/CDR2 (strictly excluding CDR3 loops) compatibility with target pMHC.

    Heavy-atom distances are computed between all non-CDR3 residues of TCR Vα/Vβ
    and all heavy atoms of the peptide (`Chain C`), weighting central/C-terminal
    peptide engagement (P4–P9) above N-terminal germline anchoring (P1–P3).
    Per empirical 141-complex HLA-A2 signaling analysis:
    - Crossing angle is treated as a binary permissive gate inside `[min, max]`
      (no linear penalty toward 67.9 deg inside the canonical window).
    - Central/C-terminal TCR footprints (`tcr_com_x_A` in `+2` to `+9 Å`) are
      rewarded while N-terminal Self-TAA drift (`< +1.5 Å`) is penalized.
    - When `mhc_res` is provided, excessive germline MHC α1-over-α2 bias,
      HLA Arg65 clamping, and hydrophobic MHC packing are gently penalized.
    """
    gate_cfg = gates or GeometryGates()
    clash_sq = clash_cutoff * clash_cutoff
    contact_sq = contact_cutoff * contact_cutoff

    pep_atoms_pos: list[tuple[Vec3, int]] = [
        (atom.coords, pep_idx)
        for pep_idx, res in enumerate(peptide_res, start=1)
        for atom in res.heavy_atoms()
    ]

    germline_atoms: list[tuple[Vec3, bool]] = []
    for chain_res, span in ((tcr_alpha_res, cdr3a_span), (tcr_beta_res, cdr3b_span)):
        for idx, res in enumerate(chain_res):
            if span is not None and span[0] <= idx <= span[1]:
                continue
            is_hyd = res.resname.upper() in _HYDROPHOBIC_RESNAMES
            for atom in res.heavy_atoms():
                germline_atoms.append((atom.coords, is_hyd))

    clashes = 0
    contacts_nterm = 0
    contacts_cterm = 0
    for (gx, gy, gz), _ in germline_atoms:
        for (px, py, pz), pep_pos in pep_atoms_pos:
            dx = gx - px
            if abs(dx) > contact_cutoff:
                continue
            dy = gy - py
            if abs(dy) > contact_cutoff:
                continue
            dz = gz - pz
            d2 = dx * dx + dy * dy + dz * dz
            if d2 < clash_sq:
                clashes += 1
            elif d2 <= contact_sq:
                if pep_pos <= 3:
                    contacts_nterm += 1
                else:
                    contacts_cterm += 1

    contacts = contacts_nterm + contacts_cterm

    # Binary crossing-angle gate: 0 penalty anywhere inside the canonical [min, max] window.
    if crossing_angle_deg < gate_cfg.crossing_angle_min_deg:
        angle_penalty = 0.5 * (gate_cfg.crossing_angle_min_deg - crossing_angle_deg)
    elif crossing_angle_deg > gate_cfg.crossing_angle_max_deg:
        angle_penalty = 0.5 * (crossing_angle_deg - gate_cfg.crossing_angle_max_deg)
    else:
        angle_penalty = 0.0

    incident_penalty = 0.06 * max(0.0, incident_angle_deg)
    polarity_penalty = 0.0 if canonical_polarity else 25.0
    # Favor P4-P9 germline complementarity over N-terminal P1-P3 Self-TAA anchoring.
    contact_bonus = 1.6 * math.log1p(contacts_cterm) + 0.4 * math.log1p(contacts_nterm)
    prior_bonus = 3.0 * expression_prior
    clash_penalty = 5.0 * clashes

    # Empirical TCR CoM X footprint shaping (sweet spot +3 to +8 A; penalize < +1.5 A).
    footprint_adj = 0.0
    if tcr_com_x_A is not None:
        if 3.0 <= tcr_com_x_A <= 8.0:
            footprint_adj = 1.5
        elif 1.5 <= tcr_com_x_A < 3.0:
            footprint_adj = 1.5 * ((tcr_com_x_A - 1.5) / 1.5)
        elif 8.0 < tcr_com_x_A <= 11.0:
            footprint_adj = 1.5 * (1.0 - (tcr_com_x_A - 8.0) / 3.0)
        elif tcr_com_x_A < 1.5:
            footprint_adj = -0.5 * min(5.0, 1.5 - tcr_com_x_A)
        else:
            footprint_adj = -0.3 * min(5.0, tcr_com_x_A - 11.0)

    # Optional germline-MHC anti-self-TAA / anti-hydrophobic-MHC penalty.
    mhc_self_penalty = 0.0
    if mhc_res and germline_atoms:
        hla_surf = [
            res
            for res in mhc_res
            if (res.seqid in HLA_ALPHA1_HELIX_RANGE) or (res.seqid in HLA_ALPHA2_HELIX_RANGE)
        ]
        if hla_surf:
            mhc_pts = [atom.coords for res in hla_surf for atom in res.heavy_atoms()]
            if mhc_pts:
                minx = min(p[0] for p in mhc_pts) - contact_cutoff
                maxx = max(p[0] for p in mhc_pts) + contact_cutoff
                miny = min(p[1] for p in mhc_pts) - contact_cutoff
                maxy = max(p[1] for p in mhc_pts) + contact_cutoff
                minz = min(p[2] for p in mhc_pts) - contact_cutoff
                maxz = max(p[2] for p in mhc_pts) + contact_cutoff
                near_germ = [
                    (gx, gy, gz, ghyd)
                    for (gx, gy, gz), ghyd in germline_atoms
                    if minx <= gx <= maxx and miny <= gy <= maxy and minz <= gz <= maxz
                ]
                a1_cts = 0
                a2_cts = 0
                r65_cts = 0
                hydro_mhc_cts = 0
                for res in hla_surf:
                    is_a1 = res.seqid in HLA_ALPHA1_HELIX_RANGE
                    is_a2 = res.seqid in HLA_ALPHA2_HELIX_RANGE
                    is_r65 = res.seqid == 65
                    is_hyd = res.resname.upper() in _HYDROPHOBIC_RESNAMES
                    for atom in res.heavy_atoms():
                        mx, my, mz = atom.coords
                        for gx, gy, gz, ghyd in near_germ:
                            dx = gx - mx
                            if abs(dx) > contact_cutoff:
                                continue
                            dy = gy - my
                            if abs(dy) > contact_cutoff:
                                continue
                            dz = gz - mz
                            if dx * dx + dy * dy + dz * dz <= contact_sq:
                                if is_a1:
                                    a1_cts += 1
                                if is_a2:
                                    a2_cts += 1
                                if is_r65:
                                    r65_cts += 1
                                if is_hyd and ghyd:
                                    hydro_mhc_cts += 1
                helix_tot = a1_cts + a2_cts
                if helix_tot >= 10:
                    a1_frac = a1_cts / helix_tot
                    if a1_frac > 0.65:
                        mhc_self_penalty += 2.0 * min(1.0, (a1_frac - 0.65) / 0.25)
                if r65_cts > 35:
                    mhc_self_penalty += 1.5 * min(1.5, (r65_cts - 35.0) / 35.0)
                if hydro_mhc_cts > 35:
                    mhc_self_penalty += 1.5 * min(1.5, (hydro_mhc_cts - 35.0) / 25.0)

    total = (
        contact_bonus
        + prior_bonus
        + footprint_adj
        - angle_penalty
        - incident_penalty
        - clash_penalty
        - polarity_penalty
        - mhc_self_penalty
    )
    return GermlineFitScore(
        germline_pep_clashes=clashes,
        germline_pep_contacts=contacts,
        expression_prior=round(expression_prior, 4),
        angle_penalty=round(angle_penalty, 4),
        incident_penalty=round(incident_penalty, 4),
        germline_score=round(total, 4),
    )


# ---------------------------------------------------------------------------
# Docked twin construction & Modal conformer staging
# ---------------------------------------------------------------------------


def _pair_groove_ca_coords(
    mobile_st: StructureData,
    mobile_mhc_chain: str,
    target_st: StructureData,
    target_mhc_chain: str = CHAIN_HLA_HEAVY,
) -> tuple[list[Vec3], list[Vec3]]:
    """Pair HLA-A*02:01 α1-α2 groove Cα coordinates (residues 1-180) between two structures."""
    mob_ca = mobile_st.chain_ca_map(mobile_mhc_chain)
    tgt_ca = target_st.chain_ca_map(target_mhc_chain)
    shared = [i for i in HLA_GROOVE_RANGE if i in mob_ca and i in tgt_ca]
    if len(shared) >= 20:
        return [mob_ca[i] for i in shared], [tgt_ca[i] for i in shared]

    # Fallback: pair by overlapping sequential groove positions when crystal numbering is offset.
    mob_list = [
        ca
        for r in mobile_st.chains.get(mobile_mhc_chain, [])[:180]
        if (ca := r.ca_coords()) is not None
    ]
    tgt_list = [
        ca
        for r in target_st.chains.get(target_mhc_chain, [])[:180]
        if (ca := r.ca_coords()) is not None
    ]
    n_pair = min(len(mob_list), len(tgt_list), 180)
    if n_pair < 20:
        raise ValueError(f"Insufficient shared groove Cα atoms for superposition ({n_pair}).")
    return mob_list[:n_pair], tgt_list[:n_pair]


def _normalize_pmhc_chains(structure: StructureData, name: str) -> StructureData:
    """Copy target pMHC chains into canonical A/B/C identifiers with sequential numbering."""
    out_chains: dict[str, list[ResidueData]] = {}
    identity_r = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    zero_t = (0.0, 0.0, 0.0)
    for cid in (CHAIN_HLA_HEAVY, CHAIN_B2M, CHAIN_PEPTIDE):
        if cid in structure.chains:
            out_chains[cid] = _transform_residues(
                structure.chains[cid],
                identity_r,
                zero_t,
                cid,
                renumber_from=1,
            )
    return StructureData(name=name, chains=out_chains)


def _align_pmhc_to_frame(
    pmhc_st: StructureData,
    target_st: StructureData,
    name: str,
) -> StructureData:
    """Superpose a WT/decoy pMHC conformer onto the target pMHC α1-α2 groove frame."""
    mob_pts, tgt_pts = _pair_groove_ca_coords(pmhc_st, CHAIN_HLA_HEAVY, target_st, CHAIN_HLA_HEAVY)
    rot, trans, _ = kabsch_align(mob_pts, tgt_pts)
    out_chains: dict[str, list[ResidueData]] = {}
    for cid in (CHAIN_HLA_HEAVY, CHAIN_B2M, CHAIN_PEPTIDE):
        if cid in pmhc_st.chains:
            out_chains[cid] = _transform_residues(
                pmhc_st.chains[cid],
                rot,
                trans,
                cid,
                renumber_from=1,
            )
    return StructureData(name=name, chains=out_chains)


def _make_mhc_only_chains(
    pmhc_chains: dict[str, list[ResidueData]],
    mode: Literal["remove_peptide", "poly_ala_p4_p8"] = "remove_peptide",
) -> dict[str, list[ResidueData]]:
    """Create MHC-only contrastive baseline chains by removing Chain C or masking P4-P8 to Ala."""
    out: dict[str, list[ResidueData]] = {}
    if CHAIN_HLA_HEAVY in pmhc_chains:
        out[CHAIN_HLA_HEAVY] = list(pmhc_chains[CHAIN_HLA_HEAVY])
    if CHAIN_B2M in pmhc_chains:
        out[CHAIN_B2M] = list(pmhc_chains[CHAIN_B2M])
    if mode == "poly_ala_p4_p8" and CHAIN_PEPTIDE in pmhc_chains:
        identity_r = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        zero_t = (0.0, 0.0, 0.0)
        overrides = {pos: "ALA" for pos in range(4, 9)}
        out[CHAIN_PEPTIDE] = _transform_residues(
            pmhc_chains[CHAIN_PEPTIDE],
            identity_r,
            zero_t,
            CHAIN_PEPTIDE,
            renumber_from=1,
            resname_overrides=overrides,
        )
    elif mode != "remove_peptide":
        raise ValueError(f"Unsupported mhc_only_mode: {mode!r}")
    return out


def build_docked_twins(
    template_st: StructureData,
    target_pmhc_st: StructureData,
    wt_pmhc_structures: dict[str, StructureData],
    *,
    scaffold_id: str,
    target_id: str,
    conformer_id: str,
    pdb_id: str,
    out_dir: Path | str,
    template_chains: dict[str, str] | None = None,
    entry: StcrdabEntry | None = None,
    ref: TCRReference | None = None,
    gates: GeometryGates | None = None,
    mhc_only_mode: Literal["remove_peptide", "poly_ala_p4_p8"] = "remove_peptide",
    min_v_identity: float = 0.70,
    thread_wildtype_germline: bool = True,
    germline_repacked: bool = False,
) -> tuple[ScaffoldRecord, DockingGeometry, GermlineFitScore] | None:
    """Align a template TCR onto a positive pMHC + all WT decoys and write 5-chain twin CIFs.

    Writes:
      - ``{out_dir}/docked/{target_id}/{scaffold_id}_target.cif``
      - ``{out_dir}/docked/{target_id}/{scaffold_id}_wt_{wt_id}.cif`` (for every WT conformer)
      - ``{out_dir}/docked/{target_id}/{scaffold_id}_mhc_only.cif``

    Returns ``None`` if TCRAFT germline mapping fails (unknown V/J, bad CDR3 length/anchors,
    low V-gene identity, or missing chains). Note: geometry-gate filtering is left to the
    caller so callers can inspect raw geometry if desired.
    """
    reference = ref or load_reference()
    gate_cfg = gates or GeometryGates()
    roles = template_chains or identify_complex_chains(template_st, entry=entry, ref=reference)
    required = ("mhc_chain", "alpha_chain", "beta_chain")
    if any(r not in roles for r in required):
        logger.debug("PDB %s missing required chains: found=%s", pdb_id, roles)
        return None

    alpha_raw = template_st.chains[roles["alpha_chain"]]
    beta_raw = template_st.chains[roles["beta_chain"]]
    alpha_info = extract_tcr_cdr3_and_genes(
        template_st.chain_sequence(roles["alpha_chain"]),
        "alpha",
        reference,
        metadata_v=entry.v_alpha if entry else None,
        metadata_j=entry.j_alpha if entry else None,
        metadata_cdr3=entry.cdr3_alpha if entry else None,
        min_v_identity=min_v_identity,
    )
    beta_info = extract_tcr_cdr3_and_genes(
        template_st.chain_sequence(roles["beta_chain"]),
        "beta",
        reference,
        metadata_v=entry.v_beta if entry else None,
        metadata_j=entry.j_beta if entry else None,
        metadata_cdr3=entry.cdr3_beta if entry else None,
        min_v_identity=min_v_identity,
    )
    if alpha_info is None or beta_info is None:
        return None

    # Trim crystal TCR chains to their variable domains (Vα / Vβ).
    alpha_var_raw = alpha_raw[: alpha_info["v_domain_end_idx"] + 1]
    beta_var_raw = beta_raw[: beta_info["v_domain_end_idx"] + 1]

    # Align crystal complex onto target HLA-A*02:01 α1-α2 groove (Chain A residues 1-180).
    mob_pts, tgt_pts = _pair_groove_ca_coords(
        template_st, roles["mhc_chain"], target_pmhc_st, CHAIN_HLA_HEAVY
    )
    rot, trans, _ = kabsch_align(mob_pts, tgt_pts)

    tcr_d = _transform_residues(alpha_var_raw, rot, trans, CHAIN_TCR_ALPHA, renumber_from=1)
    tcr_e = _transform_residues(beta_var_raw, rot, trans, CHAIN_TCR_BETA, renumber_from=1)

    if thread_wildtype_germline:
        tcr_d, n_mut_a = thread_tcr_to_wildtype_germline(
            tcr_d,
            "alpha",
            alpha_info["v_gene"],
            alpha_info["j_gene"],
            (alpha_info["cdr3_start_idx"], alpha_info["cdr3_end_idx"]),
            ref=reference,
        )
        tcr_e, n_mut_b = thread_tcr_to_wildtype_germline(
            tcr_e,
            "beta",
            beta_info["v_gene"],
            beta_info["j_gene"],
            (beta_info["cdr3_start_idx"], beta_info["cdr3_end_idx"]),
            ref=reference,
        )
        if n_mut_a or n_mut_b:
            logger.debug(
                "Scaffold %s threaded to WT germline (alpha=%d, beta=%d mutated).",
                scaffold_id,
                n_mut_a,
                n_mut_b,
            )

    target_base = _normalize_pmhc_chains(target_pmhc_st, name=f"{scaffold_id}_target")
    target_chains = {
        **target_base.chains,
        CHAIN_TCR_ALPHA: tcr_d,
        CHAIN_TCR_BETA: tcr_e,
    }
    target_complex = StructureData(name=f"{scaffold_id}_target", chains=target_chains)

    geom = compute_docking_geometry(target_complex)
    expr_prior = score_v_pair_expression_prior(
        alpha_info["v_gene"], beta_info["v_gene"], ref=reference
    )
    fit = score_germline_fit(
        tcr_d,
        tcr_e,
        target_chains.get(CHAIN_PEPTIDE, []),
        cdr3a_span=(alpha_info["cdr3_start_idx"], alpha_info["cdr3_end_idx"]),
        cdr3b_span=(beta_info["cdr3_start_idx"], beta_info["cdr3_end_idx"]),
        crossing_angle_deg=geom.crossing_angle_deg,
        incident_angle_deg=geom.incident_angle_deg,
        canonical_polarity=geom.canonical_polarity,
        expression_prior=expr_prior,
        gates=gate_cfg,
        tcr_com_x_A=geom.tcr_com_x_A,
        mhc_res=target_chains.get(CHAIN_HLA_HEAVY, []),
    )

    docked_dir = Path(out_dir) / "docked" / target_id
    target_cif = write_mmcif(target_complex, docked_dir / f"{scaffold_id}_target.cif")

    wt_paths: dict[str, str] = {}
    for wt_id, wt_st in wt_pmhc_structures.items():
        wt_aligned = _align_pmhc_to_frame(wt_st, target_base, name=f"{scaffold_id}_wt_{wt_id}")
        wt_complex = StructureData(
            name=f"{scaffold_id}_wt_{wt_id}",
            chains={
                **wt_aligned.chains,
                CHAIN_TCR_ALPHA: tcr_d,
                CHAIN_TCR_BETA: tcr_e,
            },
        )
        wt_path = write_mmcif(wt_complex, docked_dir / f"{scaffold_id}_wt_{wt_id}.cif")
        wt_paths[wt_id] = str(wt_path)

    mhc_only_base = _make_mhc_only_chains(target_base.chains, mode=mhc_only_mode)
    mhc_only_complex = StructureData(
        name=f"{scaffold_id}_mhc_only",
        chains={
            **mhc_only_base,
            CHAIN_TCR_ALPHA: tcr_d,
            CHAIN_TCR_BETA: tcr_e,
        },
    )
    mhc_only_cif = write_mmcif(mhc_only_complex, docked_dir / f"{scaffold_id}_mhc_only.cif")

    record = ScaffoldRecord(
        scaffold_id=scaffold_id,
        target_id=target_id,
        positive_conformer_id=conformer_id,
        pdb_id=pdb_id.upper(),
        v_alpha=alpha_info["v_gene"],
        j_alpha=alpha_info["j_gene"],
        v_beta=beta_info["v_gene"],
        j_beta=beta_info["j_gene"],
        template_cdr3_alpha=alpha_info["cdr3"],
        template_cdr3_beta=beta_info["cdr3"],
        cdr3a_len=len(alpha_info["cdr3"]),
        cdr3b_len=len(beta_info["cdr3"]),
        crossing_angle_deg=geom.crossing_angle_deg,
        incident_angle_deg=geom.incident_angle_deg,
        canonical_polarity=geom.canonical_polarity,
        germline_pep_clashes=fit.germline_pep_clashes,
        germline_pep_contacts=fit.germline_pep_contacts,
        germline_score=fit.germline_score,
        docked_target_cif=str(target_cif),
        docked_wt_cifs_json=json.dumps(wt_paths, sort_keys=True),
        docked_mhc_only_cif=str(mhc_only_cif),
        v_alpha_identity=alpha_info["v_identity"],
        v_beta_identity=beta_info["v_identity"],
        germline_repacked=germline_repacked,
    )
    return record, geom, fit


def local_conformer_path(
    cache_dir: Path | str,
    target_id: str,
    conformer: ConformerSpec,
    *,
    manifest_dir: Path | str | None = None,
) -> Path:
    """Resolve the local cached path for a manifest pMHC conformer mmCIF."""
    return resolve_conformer_path(conformer, cache_dir, target_id, manifest_dir=manifest_dir)


def stage_target_conformers_from_modal(
    manifest: DesignManifest,
    *,
    targets: Sequence[str] | None = None,
    cache_dir: Path | str | None = None,
    manifest_dir: Path | str | None = None,
    include_eval_conformers: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Path]:
    """Fetch manifest pMHC conformer CIFs from Modal volume into local cache when missing."""
    base_dir = Path(cache_dir) if cache_dir is not None else Path(manifest.local_cache_dir)
    selected_targets = list(targets) if targets else list(manifest.targets.keys())
    modal_bin = shutil.which("modal")
    staged: dict[str, Path] = {}

    for tid in selected_targets:
        if tid not in manifest.targets:
            raise KeyError(f"Unknown target_id {tid!r} in manifest.")
        tspec: TargetDesignSpec = manifest.targets[tid]
        conformers = (
            tspec.conformers
            if include_eval_conformers
            else (*tspec.positive_design_conformers, *tspec.negative_eval_conformers)
        )
        for conf in conformers:
            dest = local_conformer_path(base_dir, tid, conf, manifest_dir=manifest_dir)
            staged[conf.conformer_id] = dest
            if conf.local_path:
                if not dest.is_file():
                    raise FileNotFoundError(
                        f"Conformer {conf.conformer_id} specifies local_path="
                        f"{conf.local_path!r}, but file does not exist at {dest}."
                    )
                continue
            if dest.is_file() and not overwrite:
                continue
            if not conf.modal_path:
                raise FileNotFoundError(
                    f"Conformer {conf.conformer_id} missing at {dest} and has no modal_path."
                )
            cmd = [
                modal_bin or "modal",
                "volume",
                "get",
                manifest.modal_runs_volume,
                conf.modal_path,
                str(dest),
            ]
            if dry_run:
                logger.info("[dry-run] Would run: %s", " ".join(cmd))
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if modal_bin is None:
                raise RuntimeError(
                    f"Conformer {conf.conformer_id} missing at {dest} and `modal` CLI not found."
                )
            logger.info("Staging %s -> %s", conf.modal_path, dest)
            subprocess.run(cmd, check=True)
    return staged


def build_dock_atlas(
    manifest: DesignManifest,
    *,
    targets: Sequence[str] | None = None,
    out_dir: Path | str | None = None,
    manifest_dir: Path | str | None = None,
    top_k_per_conformer: int = 15,
    max_per_v_pair: int = 2,
    max_per_v_alpha: int = 3,
    offline_pdb_dir: Path | str | None = None,
    offline_metadata: Path | str | None = None,
    max_resolution: float = 3.5,
    max_templates: int = 200,
    min_v_identity: float = 0.95,
    max_germline_clashes: int = 1,
    thread_wildtype_germline: bool = True,
    allow_clashing_backfill: bool = False,
    mhc_only_mode: Literal["remove_peptide", "poly_ala_p4_p8"] = "remove_peptide",
    allow_network: bool = True,
    ref: TCRReference | None = None,
    dry_run: bool = False,
) -> list[ScaffoldRecord]:
    """Build and rank the contrastive dock atlas for selected targets and design conformers.

    Writes ``dock_atlas_scaffolds.csv`` under ``out_dir`` using
    ``DOCK_ATLAS_COLUMNS``. When ``dry_run`` is True, avoids network fetches and
    skips writing docked CIFs/CSV unless local inputs are already staged.
    """
    reference = ref or load_reference()
    base_dir = Path(out_dir) if out_dir is not None else Path(manifest.local_cache_dir)
    selected_targets = list(targets) if targets else list(manifest.targets.keys())
    pdb_cache_dir = base_dir / "pdb_cache"
    meta_cache = base_dir / "stcrdab_hla_a0201_cache.tsv"

    entries = fetch_stcrdab_hla_a0201_metadata(
        cache_path=meta_cache,
        offline_tsv=offline_metadata,
        max_resolution=max_resolution,
        peptide_length=9,
        allow_network=allow_network and not dry_run,
        max_rcsb_hits=max(300, max_templates),
        hla_seq=manifest.hla_a0201_heavy_seq,
    )
    if offline_pdb_dir is not None and not entries:
        off = Path(offline_pdb_dir)
        if off.is_dir():
            seen: set[str] = set()
            for p in sorted(off.iterdir()):
                if not p.is_file():
                    continue
                if p.suffix.lower() not in {".cif", ".pdb", ".gz"}:
                    continue
                pid = p.stem.split(".")[0].upper()[:4]
                if len(pid) == 4 and pid not in seen:
                    seen.add(pid)
                    entries.append(StcrdabEntry(pdb_id=pid, source="offline_dir"))

    entries = entries[:max_templates]
    logger.info("Loaded %d candidate HLA-A*02:01 TCR metadata entries.", len(entries))

    if dry_run:
        logger.info(
            "[dry-run] Would evaluate up to %d template PDBs across targets %s.",
            len(entries),
            selected_targets,
        )
        return []

    # Fetch mmCIFs in parallel (order-preserving) before parsing and scoring.
    def _fetch_one(ent: StcrdabEntry) -> tuple[StcrdabEntry, Path | None]:
        return (
            ent,
            download_pdb_cif(
                ent.pdb_id,
                pdb_cache_dir,
                offline_dir=offline_pdb_dir,
                allow_network=allow_network,
            ),
        )

    if len(entries) > 1 and allow_network:
        with ThreadPoolExecutor(max_workers=8) as pool:
            fetched = list(pool.map(_fetch_one, entries))
    else:
        fetched = [_fetch_one(e) for e in entries]

    # Pre-load template structures and extract TCRAFT V/J/CDR3 info once across all conformers.
    loaded_templates: list[
        tuple[StcrdabEntry, StructureData, dict[str, str], dict[str, Any], dict[str, Any]]
    ] = []
    for entry, cif_path in fetched:
        if cif_path is None:
            continue
        try:
            st = read_structure(cif_path)
            roles = identify_complex_chains(st, entry=entry, ref=reference)
            if not all(k in roles for k in ("mhc_chain", "alpha_chain", "beta_chain")):
                continue
            alpha_info = extract_tcr_cdr3_and_genes(
                st.chain_sequence(roles["alpha_chain"]),
                "alpha",
                reference,
                metadata_v=entry.v_alpha,
                metadata_j=entry.j_alpha,
                metadata_cdr3=entry.cdr3_alpha,
                min_v_identity=min_v_identity,
            )
            beta_info = extract_tcr_cdr3_and_genes(
                st.chain_sequence(roles["beta_chain"]),
                "beta",
                reference,
                metadata_v=entry.v_beta,
                metadata_j=entry.j_beta,
                metadata_cdr3=entry.cdr3_beta,
                min_v_identity=min_v_identity,
            )
            if alpha_info is None or beta_info is None:
                continue
            loaded_templates.append((entry, st, roles, alpha_info, beta_info))
        except Exception as exc:
            logger.debug("Skipping template %s: %s", entry.pdb_id, exc)

    logger.info("Loaded %d valid TCR-pMHC template structures.", len(loaded_templates))
    all_records: list[ScaffoldRecord] = []

    for tid in selected_targets:
        tspec = manifest.targets[tid]
        wt_structures: dict[str, StructureData] = {}
        for wt_conf in tspec.negative_eval_conformers:
            wt_path = local_conformer_path(base_dir, tid, wt_conf, manifest_dir=manifest_dir)
            if not wt_path.is_file():
                raise FileNotFoundError(f"Missing WT conformer {wt_conf.conformer_id}: {wt_path}")
            wt_structures[wt_conf.conformer_id] = read_structure(wt_path)

        for pos_conf in tspec.positive_design_conformers:
            pos_path = local_conformer_path(base_dir, tid, pos_conf, manifest_dir=manifest_dir)
            if not pos_path.is_file():
                raise FileNotFoundError(
                    f"Missing positive conformer {pos_conf.conformer_id}: {pos_path}"
                )
            pos_st = read_structure(pos_path)

            # Score all candidates before writing final twin CIFs for top-K scaffolds.
            scored: list[
                tuple[
                    float,
                    StcrdabEntry,
                    StructureData,
                    dict[str, str],
                    dict[str, Any],
                    dict[str, Any],
                ]
            ] = []
            clashing_deferred: list[
                tuple[
                    float,
                    StcrdabEntry,
                    StructureData,
                    dict[str, str],
                    dict[str, Any],
                    dict[str, Any],
                ]
            ] = []
            for entry, tpl_st, roles, alpha_info, beta_info in loaded_templates:
                try:
                    mob_pts, tgt_pts = _pair_groove_ca_coords(
                        tpl_st, roles["mhc_chain"], pos_st, CHAIN_HLA_HEAVY
                    )
                    rot, trans, _ = kabsch_align(mob_pts, tgt_pts)
                    a_var = tpl_st.chains[roles["alpha_chain"]][
                        : alpha_info["v_domain_end_idx"] + 1
                    ]
                    b_var = tpl_st.chains[roles["beta_chain"]][
                        : beta_info["v_domain_end_idx"] + 1
                    ]
                    tcr_d = _transform_residues(a_var, rot, trans, CHAIN_TCR_ALPHA, renumber_from=1)
                    tcr_e = _transform_residues(b_var, rot, trans, CHAIN_TCR_BETA, renumber_from=1)
                    if thread_wildtype_germline:
                        tcr_d, _ = thread_tcr_to_wildtype_germline(
                            tcr_d,
                            "alpha",
                            alpha_info["v_gene"],
                            alpha_info["j_gene"],
                            (alpha_info["cdr3_start_idx"], alpha_info["cdr3_end_idx"]),
                            ref=reference,
                        )
                        tcr_e, _ = thread_tcr_to_wildtype_germline(
                            tcr_e,
                            "beta",
                            beta_info["v_gene"],
                            beta_info["j_gene"],
                            (beta_info["cdr3_start_idx"], beta_info["cdr3_end_idx"]),
                            ref=reference,
                        )
                    preview = StructureData(
                        name="preview",
                        chains={
                            **pos_st.chains,
                            CHAIN_TCR_ALPHA: tcr_d,
                            CHAIN_TCR_BETA: tcr_e,
                        },
                    )
                    geom = compute_docking_geometry(preview)
                    if not passes_geometry_gates(
                        geom.crossing_angle_deg,
                        geom.incident_angle_deg,
                        geom.canonical_polarity,
                        manifest.geometry_gates,
                        tcr_com_x_A=geom.tcr_com_x_A,
                        tcr_com_z_A=geom.tcr_com_z_A,
                    ):
                        continue
                    expr_prior = score_v_pair_expression_prior(
                        alpha_info["v_gene"], beta_info["v_gene"], ref=reference
                    )
                    fit = score_germline_fit(
                        tcr_d,
                        tcr_e,
                        pos_st.chains.get(CHAIN_PEPTIDE, []),
                        cdr3a_span=(alpha_info["cdr3_start_idx"], alpha_info["cdr3_end_idx"]),
                        cdr3b_span=(beta_info["cdr3_start_idx"], beta_info["cdr3_end_idx"]),
                        crossing_angle_deg=geom.crossing_angle_deg,
                        incident_angle_deg=geom.incident_angle_deg,
                        canonical_polarity=geom.canonical_polarity,
                        expression_prior=expr_prior,
                        gates=manifest.geometry_gates,
                        tcr_com_x_A=geom.tcr_com_x_A,
                        mhc_res=pos_st.chains.get(CHAIN_HLA_HEAVY, []),
                    )
                    cand_tuple = (
                        fit.germline_score,
                        entry,
                        tpl_st,
                        roles,
                        alpha_info,
                        beta_info,
                    )
                    if (
                        max_germline_clashes >= 0
                        and fit.germline_pep_clashes > max_germline_clashes
                    ):
                        if allow_clashing_backfill:
                            clashing_deferred.append(cand_tuple)
                        else:
                            logger.debug(
                                "Rejecting template %s on %s: germline_pep_clashes=%d > %d.",
                                entry.pdb_id,
                                pos_conf.conformer_id,
                                fit.germline_pep_clashes,
                                max_germline_clashes,
                            )
                        continue
                    scored.append(cand_tuple)
                except Exception as exc:
                    logger.debug(
                        "Template %s failed scoring on %s: %s",
                        entry.pdb_id,
                        pos_conf.conformer_id,
                        exc,
                    )

            scored.sort(key=lambda item: (-item[0], item[1].pdb_id))
            # Diversity-aware top-K: deduplicate redundant crystal structures of the same
            # (V_alpha, V_beta, CDR3a_len, CDR3b_len) signature, cap per (V_alpha, V_beta) pair,
            # and cap per V_alpha family (preventing TRAV12-2 N-terminal Self-TAA bias),
            # then backfill if fewer than top_k_per_conformer unique scaffolds pass.
            selected: list[
                tuple[
                    float,
                    StcrdabEntry,
                    StructureData,
                    dict[str, str],
                    dict[str, Any],
                    dict[str, Any],
                ]
            ] = []
            seen_sig: set[tuple[str, str, int, int]] = set()
            v_pair_counts: dict[tuple[str, str], int] = {}
            v_alpha_counts: dict[str, int] = {}
            deferred: list[
                tuple[
                    float,
                    StcrdabEntry,
                    StructureData,
                    dict[str, str],
                    dict[str, Any],
                    dict[str, Any],
                ]
            ] = []
            for item in scored:
                _, _, _, _, a_inf, b_inf = item
                va = str(a_inf["v_gene"])
                vb = str(b_inf["v_gene"])
                vp = (va, vb)
                sig = (va, vb, len(str(a_inf["cdr3"])), len(str(b_inf["cdr3"])))
                if sig in seen_sig:
                    deferred.append(item)
                    continue
                if max_per_v_pair > 0 and v_pair_counts.get(vp, 0) >= max_per_v_pair:
                    deferred.append(item)
                    continue
                if max_per_v_alpha > 0 and v_alpha_counts.get(va, 0) >= max_per_v_alpha:
                    deferred.append(item)
                    continue
                selected.append(item)
                seen_sig.add(sig)
                v_pair_counts[vp] = v_pair_counts.get(vp, 0) + 1
                v_alpha_counts[va] = v_alpha_counts.get(va, 0) + 1
                if len(selected) >= top_k_per_conformer:
                    break
            if len(selected) < top_k_per_conformer:
                for item in deferred:
                    selected.append(item)
                    if len(selected) >= top_k_per_conformer:
                        break
            if allow_clashing_backfill and len(selected) < top_k_per_conformer:
                clashing_deferred.sort(key=lambda item: (-item[0], item[1].pdb_id))
                for item in clashing_deferred:
                    selected.append(item)
                    if len(selected) >= top_k_per_conformer:
                        break

            for _, entry, tpl_st, roles, _, _ in selected:
                scaffold_id = f"{tid}_{pos_conf.conformer_id}_{entry.pdb_id}"
                built = build_docked_twins(
                    tpl_st,
                    pos_st,
                    wt_structures,
                    scaffold_id=scaffold_id,
                    target_id=tid,
                    conformer_id=pos_conf.conformer_id,
                    pdb_id=entry.pdb_id,
                    out_dir=base_dir,
                    template_chains=roles,
                    entry=entry,
                    ref=reference,
                    gates=manifest.geometry_gates,
                    mhc_only_mode=mhc_only_mode,
                    min_v_identity=min_v_identity,
                    thread_wildtype_germline=thread_wildtype_germline,
                )
                if built is not None:
                    all_records.append(built[0])

    csv_path = base_dir / "dock_atlas_scaffolds.csv"
    write_records_csv(all_records, csv_path, DOCK_ATLAS_COLUMNS)
    logger.info("Wrote %d scaffold records to %s", len(all_records), csv_path)
    return all_records


def _locate_relaxed_cif(relaxed_root: Path, orig_path: str, target_id: str) -> Path | None:
    if not orig_path:
        return None
    name = Path(orig_path).name
    for cand in (
        relaxed_root / "docked" / target_id / name,
        relaxed_root / target_id / name,
        relaxed_root / name,
    ):
        if cand.is_file():
            return cand
    return None


def _find_cdr3_span_in_chain(
    chain_seq: str,
    cdr3_seq: str,
    chain: Literal["alpha", "beta"],
    reference: TCRReference,
) -> tuple[int, int] | None:
    if cdr3_seq:
        pos = chain_seq.find(cdr3_seq)
        if pos >= 0:
            return (pos, pos + len(cdr3_seq) - 1)
    info = extract_tcr_cdr3_and_genes(chain_seq, chain, reference, min_v_identity=0.70)
    if info is None:
        return None
    return (int(info["cdr3_start_idx"]), int(info["cdr3_end_idx"]))


def rescore_relaxed_dock_atlas(
    scaffolds_csv: Path | str,
    relaxed_dir: Path | str,
    manifest: DesignManifest,
    out_csv: Path | str | None = None,
    *,
    ref: TCRReference | None = None,
    max_germline_clashes: int = 1,
) -> list[ScaffoldRecord]:
    """Re-score relaxed scaffold CIFs and emit updated ``ScaffoldRecord`` rows.

    Locates each scaffold's relaxed target/WT/MHC-only CIFs under ``relaxed_dir``
    (checking ``<relaxed_dir>/docked/<target_id>/<basename>``,
    ``<relaxed_dir>/<target_id>/<basename>``, and ``<relaxed_dir>/<basename>``),
    recomputes docking geometry and germline fit on the relaxed target CIF,
    filters out rows exceeding ``max_germline_clashes`` (when non-negative),
    and sets ``germline_repacked=True``.
    """
    reference = ref or load_reference()
    relaxed_root = Path(relaxed_dir)
    records = read_records_csv(scaffolds_csv, ScaffoldRecord)
    updated: list[ScaffoldRecord] = []

    for rec in records:
        target_cif = _locate_relaxed_cif(relaxed_root, rec.docked_target_cif, rec.target_id)
        if target_cif is None:
            logger.warning(
                "Missing relaxed target CIF for scaffold %s (expected basename %s under %s).",
                rec.scaffold_id,
                Path(rec.docked_target_cif).name,
                relaxed_root,
            )
            continue

        st = read_structure(target_cif)
        geom = compute_docking_geometry(st)
        tcr_d = st.chains.get(CHAIN_TCR_ALPHA, [])
        tcr_e = st.chains.get(CHAIN_TCR_BETA, [])
        cdr3a_span = _find_cdr3_span_in_chain(
            st.chain_sequence(CHAIN_TCR_ALPHA), rec.template_cdr3_alpha, "alpha", reference
        )
        cdr3b_span = _find_cdr3_span_in_chain(
            st.chain_sequence(CHAIN_TCR_BETA), rec.template_cdr3_beta, "beta", reference
        )
        expr_prior = score_v_pair_expression_prior(rec.v_alpha, rec.v_beta, ref=reference)
        fit = score_germline_fit(
            tcr_d,
            tcr_e,
            st.chains.get(CHAIN_PEPTIDE, []),
            cdr3a_span=cdr3a_span,
            cdr3b_span=cdr3b_span,
            crossing_angle_deg=geom.crossing_angle_deg,
            incident_angle_deg=geom.incident_angle_deg,
            canonical_polarity=geom.canonical_polarity,
            expression_prior=expr_prior,
            gates=manifest.geometry_gates,
            tcr_com_x_A=geom.tcr_com_x_A,
            mhc_res=st.chains.get(CHAIN_HLA_HEAVY, []),
        )
        if max_germline_clashes >= 0 and fit.germline_pep_clashes > max_germline_clashes:
            logger.warning(
                "Dropping relaxed scaffold %s: germline_pep_clashes=%d > %d.",
                rec.scaffold_id,
                fit.germline_pep_clashes,
                max_germline_clashes,
            )
            continue

        orig_wt_map: dict[str, str] = (
            json.loads(rec.docked_wt_cifs_json) if rec.docked_wt_cifs_json else {}
        )
        new_wt_map: dict[str, str] = {}
        for wt_id, wt_orig in orig_wt_map.items():
            relaxed_wt = _locate_relaxed_cif(relaxed_root, wt_orig, rec.target_id)
            new_wt_map[wt_id] = str(relaxed_wt) if relaxed_wt is not None else wt_orig

        relaxed_mhc = _locate_relaxed_cif(relaxed_root, rec.docked_mhc_only_cif, rec.target_id)
        new_mhc = str(relaxed_mhc) if relaxed_mhc is not None else rec.docked_mhc_only_cif

        updated.append(
            replace(
                rec,
                crossing_angle_deg=geom.crossing_angle_deg,
                incident_angle_deg=geom.incident_angle_deg,
                canonical_polarity=geom.canonical_polarity,
                germline_pep_clashes=fit.germline_pep_clashes,
                germline_pep_contacts=fit.germline_pep_contacts,
                germline_score=fit.germline_score,
                docked_target_cif=str(target_cif),
                docked_wt_cifs_json=json.dumps(new_wt_map, sort_keys=True),
                docked_mhc_only_cif=new_mhc,
                germline_repacked=True,
            )
        )

    if out_csv is not None:
        write_records_csv(updated, out_csv, DOCK_ATLAS_COLUMNS)
        logger.info("Wrote %d rescored relaxed scaffold records to %s", len(updated), out_csv)
    return updated


def format_scaffold_summary_table(records: Iterable[ScaffoldRecord]) -> str:
    """Format a compact ASCII summary table of docked scaffold records."""
    rows = list(records)
    if not rows:
        return "No scaffolds selected."
    header = (
        f"{'Scaffold':<28} {'V_alpha':<13} {'V_beta':<10} "
        f"{'L(a/b)':<7} {'Cross°':>7} {'Inc°':>6} {'Clsh':>4} {'Cnt':>4} {'Score':>7}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{r.scaffold_id:<28} {r.v_alpha:<13} {r.v_beta:<10} "
            f"{r.cdr3a_len}/{r.cdr3b_len:<5} {r.crossing_angle_deg:>7.1f} "
            f"{r.incident_angle_deg:>6.1f} {r.germline_pep_clashes:>4d} "
            f"{r.germline_pep_contacts:>4d} {r.germline_score:>7.2f}"
        )
    return "\n".join(lines)
