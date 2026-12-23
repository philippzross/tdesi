# Introduction and Installation

`tdesi` (*TCR Design*) designs and verifies paired αβ T-cell receptors against
peptide–MHC (pMHC) targets. Its core CPU toolkit — bundled TCRAFT human
germline gene tables, full-length chain assembly, manifest builder, dock atlas
superposition, ColabFold MSA caching, and design validation — requires **Python
3.11+ stdlib only**. Heavy GPU workloads run on **Modal** or **RunPod** (or
local NVIDIA GPUs).

## Pipeline Overview

```mermaid
flowchart LR
    S0["Stage 0 (Optional)\npMHC Conformer Folding\n(tdesi modal pmhc-*\n+ relax-pmhc)"] --> A["Step 0\nTarget Manifest\n(tdesi init)"]
    A --> B["Stage 1\nGermline Dock Atlas\n(tdesi atlas\n+ optional OpenMM relax)"]
    B --> C["Stage 2\nContrastive CDR3α+β\nInverse Folding\n(LigandMPNN / SolubleMPNN\n+ OLGA P_gen)"]
    C --> D["Stage 3\nStaged Co-Folding\n(Boltz-2 X-ray/MD, Decoys,\nTemplates, Protenix-MSA)"]
    D --> E["Stage 4\nMulti-Engine Consensus\nRanking & Validation\n(N Ranked TCRAFT Designs)"]
```

## Installation

`tdesi` is designed primarily for **`uv`** and **`pixi`**, while staying fully
compatible with **`pip`**.

### Option 1 — `uv` (recommended)

Install globally as a CLI tool:

```bash
# Core CLI + RunPod support (zero third-party runtime dependencies)
uv tool install "tdesi @ git+https://github.com/philippzross/tdesi.git"

# With Modal cloud GPU client
uv tool install "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"
```

Or run one-off commands without a global install:

```bash
uvx --from "git+https://github.com/philippzross/tdesi.git" tdesi info
```

For local development from a cloned checkout:

```bash
git clone https://github.com/philippzross/tdesi.git
cd tdesi
uv sync --extra modal --group dev
uv run tdesi info
```

### Option 2 — `pixi`

`pyproject.toml` defines a complete `[tool.pixi.*]` workspace with `default`,
`modal`, `structure`, `dev`, and `all` environments:

```bash
git clone https://github.com/philippzross/tdesi.git
cd tdesi
pixi install -e modal
pixi run -e modal tdesi info
```

Or add `tdesi` as a PyPI dependency in an existing Pixi workspace:

```bash
pixi add --pypi "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"
```

### Option 3 — `pip`

```bash
pip install "tdesi[modal] @ git+https://github.com/philippzross/tdesi.git"
```

### Optional Extras

| Extra | Packages | When you need it |
| :--- | :--- | :--- |
| *(none)* | Python 3.11+ stdlib only | `info`, `init`, `atlas`, `design --backend mock`, `cofold` (prepare/score/rank), `assemble`, `validate`, `runpod` |
| `modal` | `modal>=1.0` | Launching packaged GPU apps via `tdesi modal ...` |
| `structure` | `gemmi>=0.6`, `numpy>=1.26` | Local structure/coordinate utilities outside Modal containers |

## Verify Your Setup

```bash
tdesi --version
tdesi info
```

`tdesi info` prints the bundled TCRAFT reference directory, germline gene counts
(`45 TRAV / 60 TRAJ / 47 TRBV / 12 TRBJ`), default HLA-A\*02:01 decoys, and
whether `modal` and `RUNPOD_API_KEY` are available.

## Next Steps

- Run an end-to-end design pipeline from the shell: [Command-line tutorial](commandline_tutorial.md)
- Use `tdesi` as a Python library: [Python tutorial](python_tutorial.md)
- Configure Modal or RunPod GPUs: [Cloud GPU compute](cloud_compute.md)
