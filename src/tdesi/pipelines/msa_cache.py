"""Reusable germline V-gene A3M cache and ColabFold MMseqs2 MSA client (stdlib only).

Builds exact variable-domain-length unpaired/paired `.a3m` files for Protenix TCR-pMHC
co-folding by right-padding cached germline TRAV/TRBV homolog alignments with `'-'` across
each candidate's CDR3+J suffix.
"""

from __future__ import annotations

import concurrent.futures
import io
import json
import re
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tdesi.assembly import assemble_alpha, assemble_beta
from tdesi.pipelines.schemas import DesignedCandidateRecord, DesignManifest
from tdesi.reference import TCRReference, load_reference

COLABFOLD_API = "https://api.colabfold.com"
USER_AGENT = "tdesi/0.1 (msa-cache)"

_LOWER_RE = re.compile(r"[a-z]+")


def safe_gene_name(gene: str) -> str:
    """Convert an IMGT gene name (e.g. `TRAV14/DV4*01`) into a filesystem-safe stem."""
    return gene.replace("/", "_").replace("*", "_")


def aligned_col_count(a3m_seq: str) -> int:
    """Return the number of aligned (non-insertion / non-lowercase) columns in an A3M sequence."""
    return len(_LOWER_RE.sub("", a3m_seq))


def parse_a3m_text(text: str) -> list[tuple[str, str]]:
    """Parse A3M text, stripping NUL bytes, comment lines (`#...`), and whitespace."""
    cleaned = text.replace("\x00", "")
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    for raw in cleaned.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(chunks)))
            header = line
            chunks = []
        else:
            chunks.append(line.replace(" ", "").replace("\t", ""))
    if header is not None:
        records.append((header, "".join(chunks)))
    return records


def format_a3m(records: Sequence[tuple[str, str]]) -> str:
    """Serialize `(header, sequence)` pairs into A3M FASTA format."""
    lines: list[str] = []
    for hdr, seq in records:
        if not hdr.startswith(">"):
            hdr = ">" + hdr
        lines.append(hdr)
        lines.append(seq)
    return "\n".join(lines) + "\n"


def a3m_records_to_boltz_csv(
    records: Sequence[tuple[str, str]],
    out_csv: Path | str,
    *,
    max_hits: int = 4096,
) -> int:
    """Convert exact-length A3M records to Boltz-2 `key,sequence` CSV format.

    Strips lowercase insertion characters so every sequence row has the exact query length:
    query row uses key `0`, and up to `max_hits - 1` homolog rows use key `-1`.
    Returns the total number of sequence rows written (including the query row).
    """
    if not records:
        raise ValueError("Cannot convert empty A3M records to Boltz-2 CSV.")
    if max_hits < 1:
        raise ValueError(f"max_hits must be >= 1, got {max_hits}")

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    query_seq = _LOWER_RE.sub("", records[0][1])
    qlen = len(query_seq)
    lines: list[str] = ["key,sequence", f"0,{query_seq}"]
    n_rows = 1

    hits = [] if max_hits <= 1 else list(records[1:max_hits])
    for _hdr, seq in hits:
        aligned = _LOWER_RE.sub("", seq)
        if len(aligned) != qlen:
            raise ValueError(
                f"A3M column mismatch converting to Boltz CSV {out_path.name}: "
                f"got {len(aligned)}, expected {qlen}"
            )
        lines.append(f"-1,{aligned}")
        n_rows += 1

    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return n_rows


def _http_post_form(url: str, data: dict[str, str], timeout: int = 60) -> dict[str, Any]:
    body = urllib.parse.urlencode(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "User-Agent": USER_AGENT,
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_json(url: str, timeout: int = 60) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def query_colabfold_msa(
    name: str,
    sequence: str,
    *,
    mode: str = "env",
    max_retries: int = 12,
    poll_interval: float = 4.0,
) -> list[tuple[str, str]]:
    """Submit one sequence to the public ColabFold MMseqs2 API and return cleaned A3M records."""
    fasta = f">101\n{sequence}\n"
    ticket_id: str | None = None
    for attempt in range(max_retries):
        try:
            res = _http_post_form(
                f"{COLABFOLD_API}/ticket/msa",
                {"q": fasta, "mode": mode},
            )
            status = res.get("status", "")
            if status in ("RATELIMIT", "MAINTENANCE"):
                wait = min(30.0, 4.0 * (1.5**attempt))
                print(
                    f"  [{name}] submit status={status}, sleeping {wait:.1f}s...",
                    flush=True,
                )
                time.sleep(wait)
                continue
            if status == "ERROR":
                raise RuntimeError(f"ColabFold submit ERROR for {name}: {res}")
            ticket_id = res.get("id")
            if ticket_id:
                break
            raise RuntimeError(f"Unexpected submit response for {name}: {res}")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                wait = min(60.0, 10.0 * (1.5**attempt))
                print(
                    f"  [{name}] HTTP {e.code} on submit, sleeping {wait:.1f}s...",
                    flush=True,
                )
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            wait = min(25.0, 4.0 * (1.5**attempt))
            print(
                f"  [{name}] network error {e} on submit, sleeping {wait:.1f}s...",
                flush=True,
            )
            time.sleep(wait)

    if not ticket_id:
        raise RuntimeError(f"Failed to submit {name} after {max_retries} attempts")

    poll_start = time.time()
    while True:
        if time.time() - poll_start > 300:
            raise TimeoutError(f"ColabFold ticket {ticket_id} ({name}) timed out after 300s")
        try:
            st = _http_get_json(f"{COLABFOLD_API}/ticket/{ticket_id}")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            print(f"  [{name}] poll warning ({e}), retrying...", flush=True)
            time.sleep(poll_interval)
            continue
        status = st.get("status", "")
        if status == "COMPLETE":
            break
        if status in ("UNKNOWN", "RUNNING", "PENDING"):
            time.sleep(poll_interval)
            continue
        if status == "RATELIMIT":
            time.sleep(10.0)
            continue
        raise RuntimeError(f"ColabFold ticket {ticket_id} ({name}) failed: {st}")

    tar_bytes: bytes | None = None
    for attempt in range(max_retries):
        try:
            tar_bytes = _http_get_bytes(f"{COLABFOLD_API}/result/download/{ticket_id}")
            break
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            wait = min(25.0, 4.0 * (1.5**attempt))
            print(
                f"  [{name}] download error {e}, sleeping {wait:.1f}s...",
                flush=True,
            )
            time.sleep(wait)
    if tar_bytes is None:
        raise RuntimeError(f"Failed to download {ticket_id} ({name})")

    qlen = len(sequence)
    merged: list[tuple[str, str]] = [(">query", sequence)]
    seen_seqs: set[str] = {sequence}
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        names = {m.name: m for m in tf.getmembers() if m.isfile()}
        ordered_files = [
            fn
            for fn in ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m", "pdb70.a3m")
            if fn in names
        ]
        if not ordered_files:
            ordered_files = sorted(fn for fn in names if fn.endswith(".a3m"))
        if not ordered_files:
            raise RuntimeError(f"No .a3m files in tarball for {name}: {list(names)}")

        for fn in ordered_files:
            fobj = tf.extractfile(names[fn])
            if fobj is None:
                continue
            raw_text = fobj.read().decode("utf-8", errors="ignore")
            recs = parse_a3m_text(raw_text)
            for idx, (hdr, seq) in enumerate(recs):
                if idx == 0 and seq.upper() == sequence:
                    continue
                if aligned_col_count(seq) != qlen:
                    continue
                if seq in seen_seqs:
                    continue
                seen_seqs.add(seq)
                merged.append((hdr, seq))

    return merged


def write_padded_candidate_a3m(
    v_records: Sequence[tuple[str, str]],
    v_len: int,
    assembled_seq: str,
    out_unpaired: Path | str,
    out_paired: Path | str,
    *,
    max_hits: int = 4096,
) -> dict[str, Any]:
    """Write exact candidate-length unpaired A3M (right-padded with `'-'`) and paired query A3M."""
    target_len = len(assembled_seq)
    if target_len < v_len:
        raise ValueError(f"Assembled sequence shorter than V gene: {target_len} < {v_len}")
    pad = "-" * (target_len - v_len)

    out_u = Path(out_unpaired)
    out_p = Path(out_paired)
    out_u.parent.mkdir(parents=True, exist_ok=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    out_recs: list[tuple[str, str]] = [(">query", assembled_seq)]
    # v_records[0] is the germline V-gene query itself; skip it and keep up to max_hits - 1 hits.
    hits = list(v_records[1:]) if v_records else []
    hits = [] if max_hits <= 1 else hits[: max_hits - 1]

    for hdr, seq in hits:
        got_v_cols = aligned_col_count(seq)
        if got_v_cols != v_len:
            raise ValueError(
                f"V-gene A3M column mismatch for {out_u.name}: got {got_v_cols}, expected {v_len}"
            )
        padded = seq + pad
        got_padded_cols = aligned_col_count(padded)
        if got_padded_cols != target_len:
            raise ValueError(
                f"Padded A3M column mismatch for {out_u.name}: "
                f"got {got_padded_cols}, expected {target_len}"
            )
        out_recs.append((hdr, padded))

    out_u.write_text(format_a3m(out_recs), encoding="utf-8")
    out_p.write_text(f">query\n{assembled_seq}\n", encoding="utf-8")
    return {
        "n_unpaired": len(out_recs),
        "n_paired": 1,
        "seq_len": target_len,
        "v_len": v_len,
        "pad_len": target_len - v_len,
    }


def _is_valid_cached_a3m(path: Path, expected_seq: str) -> list[tuple[str, str]] | None:
    if not path.is_file():
        return None
    recs = parse_a3m_text(path.read_text(encoding="utf-8"))
    qlen = len(expected_seq)
    if not recs or recs[0][1] != expected_seq:
        return None
    if any(aligned_col_count(seq) != qlen for _, seq in recs):
        return None
    return recs


def ensure_pmhc_msa_files(
    hla_seq: str,
    b2m_seq: str,
    msa_dir: str | Path,
    *,
    fetch_missing: bool = True,
    mode: str = "env",
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, dict[str, Any]]]:
    """Verify (or fetch via ColabFold MMseqs2) core HLA heavy & B2M A3M files in ``msa_dir``."""
    msa_root = Path(msa_dir)
    msa_root.mkdir(parents=True, exist_ok=True)
    core_files: dict[str, dict[str, Any]] = {}
    core_recs: dict[str, list[tuple[str, str]]] = {}
    core_specs = [
        ("heavy_unpaired.a3m", "hla_heavy", hla_seq, False),
        ("heavy_paired.a3m", "hla_heavy", hla_seq, True),
        ("b2m_unpaired.a3m", "human_b2m", b2m_seq, False),
        ("b2m_paired.a3m", "human_b2m", b2m_seq, True),
    ]
    for fname, label, exp_seq, is_paired in core_specs:
        path = msa_root / fname
        recs = _is_valid_cached_a3m(path, exp_seq)
        cached = recs is not None
        if recs is None:
            if not fetch_missing:
                raise FileNotFoundError(
                    f"Missing or invalid core MSA file: {path}. "
                    "Provide valid cached A3Ms or pass fetch_missing=True."
                )
            if is_paired:
                recs = [(">query", exp_seq)]
                path.write_text(format_a3m(recs), encoding="utf-8")
            else:
                recs = query_colabfold_msa(label, exp_seq, mode=mode)
                path.write_text(format_a3m(recs), encoding="utf-8")
        core_recs[fname] = recs
        core_files[fname] = {
            "n_seqs": len(recs),
            "seq_len": len(exp_seq),
            "bad_cols": 0,
            "cached": cached,
        }
    return core_recs, core_files


def build_candidate_msa_cache(
    candidates: Sequence[DesignedCandidateRecord],
    manifest: DesignManifest,
    msa_dir: str | Path,
    *,
    ref: TCRReference | None = None,
    fetch_missing: bool = False,
    max_hits: int = 4096,
    mode: str = "env",
    delay_sec: float = 2.0,
    workers: int = 3,
    emit_boltz_csv: bool = True,
) -> dict[str, Any]:
    """Verify/fetch core & V-gene MSAs and emit exact-length candidate `.a3m` (and `.csv`) files."""
    reference = ref or load_reference()
    msa_root = Path(msa_dir)
    v_dir = msa_root / "v_genes"
    chains_dir = msa_root / "chains"
    pep_dir = msa_root / "peptides"
    for d in (msa_root, v_dir, chains_dir, pep_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Verify (or fetch when fetch_missing=True) core HLA heavy & B2M A3Ms.
    core_recs, core_files = ensure_pmhc_msa_files(
        manifest.hla_a0201_heavy_seq,
        manifest.human_b2m_seq,
        msa_root,
        fetch_missing=fetch_missing,
        mode=mode,
    )

    if emit_boltz_csv:
        a3m_records_to_boltz_csv(
            core_recs["heavy_unpaired.a3m"], msa_root / "heavy.csv", max_hits=max_hits
        )
        a3m_records_to_boltz_csv(
            core_recs["b2m_unpaired.a3m"], msa_root / "b2m.csv", max_hits=max_hits
        )

    # 2. Verify (or fetch) unique germline TRAV/TRBV A3Ms.
    trav_genes = sorted({c.V_alpha for c in candidates})
    trbv_genes = sorted({c.V_beta for c in candidates})
    all_genes: list[tuple[str, str, str]] = [
        ("alpha", g, reference.trav[g]) for g in trav_genes
    ] + [("beta", g, reference.trbv[g]) for g in trbv_genes]

    v_gene_cache: dict[str, list[tuple[str, str]]] = {}
    v_gene_stats: dict[str, dict[str, Any]] = {}
    missing_genes: list[tuple[str, str, str, Path]] = []
    for chain, gene, seq in all_genes:
        out_path = v_dir / f"{safe_gene_name(gene)}_unpaired.a3m"
        recs = _is_valid_cached_a3m(out_path, seq)
        if recs is not None:
            v_gene_cache[gene] = recs
            v_gene_stats[gene] = {
                "chain": chain,
                "seq_len": len(seq),
                "n_raw_seqs": len(recs),
                "cached": True,
            }
            continue
        if not fetch_missing:
            raise FileNotFoundError(
                f"Missing or invalid germline V-gene MSA cache: {out_path}. "
                "Provide cached v_genes/*.a3m files or pass fetch_missing=True."
            )
        missing_genes.append((chain, gene, seq, out_path))

    if missing_genes:
        submit_lock = threading.Lock()
        last_submit = [0.0]

        def _fetch_one(
            item: tuple[str, str, str, Path],
        ) -> tuple[str, str, list[tuple[str, str]], float]:
            chain, gene, seq, out_path = item
            with submit_lock:
                wait = delay_sec - (time.monotonic() - last_submit[0])
                if wait > 0:
                    time.sleep(wait)
                last_submit[0] = time.monotonic()
            t0 = time.perf_counter()
            recs = query_colabfold_msa(gene, seq, mode=mode)
            elapsed = time.perf_counter() - t0
            out_path.write_text(format_a3m(recs), encoding="utf-8")
            return chain, gene, recs, elapsed

        n_workers = max(1, min(workers, len(missing_genes)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            for chain, gene, recs, elapsed in pool.map(_fetch_one, missing_genes):
                v_gene_cache[gene] = recs
                v_gene_stats[gene] = {
                    "chain": chain,
                    "seq_len": len(recs[0][1]),
                    "n_raw_seqs": len(recs),
                    "fetch_sec": round(elapsed, 2),
                    "cached": False,
                }

    # 3. Emit single-sequence peptide A3Ms.
    peptide_set: set[str] = set()
    for c in candidates:
        if c.Epitope:
            peptide_set.add(c.Epitope.strip().upper())
        tspec = manifest.targets.get(c.target_id)
        if tspec is not None:
            peptide_set.add(tspec.peptide.strip().upper())
            peptide_set.add(tspec.wt_peptide.strip().upper())
    peptides = sorted(peptide_set)
    for pep in peptides:
        (pep_dir / f"{pep}.a3m").write_text(f">query\n{pep}\n", encoding="utf-8")

    # 4. Emit exact-length candidate alpha/beta unpaired & paired A3Ms (and Boltz-2 CSVs).
    alpha_depths: list[int] = []
    beta_depths: list[int] = []
    for c in candidates:
        alpha_var = assemble_alpha(
            c.V_alpha, c.CDR3_alpha, c.J_alpha, reference, include_constant=False
        )
        beta_var = assemble_beta(
            c.V_beta, c.CDR3_beta, c.J_beta, reference, include_constant=False
        )
        au_path = chains_dir / f"{c.candidate_id}_alpha_unpaired.a3m"
        ap_path = chains_dir / f"{c.candidate_id}_alpha_paired.a3m"
        bu_path = chains_dir / f"{c.candidate_id}_beta_unpaired.a3m"
        bp_path = chains_dir / f"{c.candidate_id}_beta_paired.a3m"
        a_info = write_padded_candidate_a3m(
            v_gene_cache[c.V_alpha],
            len(reference.trav[c.V_alpha]),
            alpha_var,
            au_path,
            ap_path,
            max_hits=max_hits,
        )
        b_info = write_padded_candidate_a3m(
            v_gene_cache[c.V_beta],
            len(reference.trbv[c.V_beta]),
            beta_var,
            bu_path,
            bp_path,
            max_hits=max_hits,
        )
        if emit_boltz_csv:
            a3m_records_to_boltz_csv(
                parse_a3m_text(au_path.read_text(encoding="utf-8")),
                chains_dir / f"{c.candidate_id}_alpha.csv",
                max_hits=max_hits,
            )
            a3m_records_to_boltz_csv(
                parse_a3m_text(bu_path.read_text(encoding="utf-8")),
                chains_dir / f"{c.candidate_id}_beta.csv",
                max_hits=max_hits,
            )
        alpha_depths.append(int(a_info["n_unpaired"]))
        beta_depths.append(int(b_info["n_unpaired"]))

    raw_depths = sorted(int(v["n_raw_seqs"]) for v in v_gene_stats.values())
    summary: dict[str, Any] = {
        "msa_dir": str(msa_root),
        "max_hits_per_chain": max_hits,
        "colabfold_mode": mode,
        "emit_boltz_csv": emit_boltz_csv,
        "n_candidates": len(candidates),
        "peptides": peptides,
        "core_mhc_msas": core_files,
        "n_trav_genes": len(trav_genes),
        "n_trbv_genes": len(trbv_genes),
        "v_gene_depth_min": raw_depths[0] if raw_depths else 0,
        "v_gene_depth_median": raw_depths[len(raw_depths) // 2] if raw_depths else 0,
        "v_gene_depth_max": raw_depths[-1] if raw_depths else 0,
        "alpha_chain_depth_min": min(alpha_depths) if alpha_depths else 0,
        "alpha_chain_depth_max": max(alpha_depths) if alpha_depths else 0,
        "beta_chain_depth_min": min(beta_depths) if beta_depths else 0,
        "beta_chain_depth_max": max(beta_depths) if beta_depths else 0,
        "v_genes": v_gene_stats,
    }
    (msa_root / "msa_depth_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
