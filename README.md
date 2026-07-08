# Power-Trace Side-Channel Attack on Quantum Circuits

Reconstructing an unknown quantum circuit from its **control-pulse power trace**,
using Qiskit Pulse schedules and a mixed-integer program (Gurobi) to solve
the resulting sparse-recovery problem.

This is a working sample from a larger project (extended to 3+ qubit
circuits and larger gate sets); this repo shows the core 2-qubit
proof-of-concept end to end.

## Background

Superconducting quantum computers execute gates as microwave pulses
(Drag and GaussianSquare envelopes in Qiskit's transpiled schedules).
Each basis gate (`X`, `SX`, `CX`) has a distinct, repeatable pulse shape and
duration on a given backend. If an attacker can observe a power/EM trace of
the controller electronics while a victim circuit runs, that trace is —
at least approximately — a sum of known per-gate signal signatures shifted
in time by when each gate fired.

This is the same threat model as:

> Xu, Y. et al. **"Exploration of Power Side-Channel Vulnerabilities in
> Quantum Computer Controllers."** IACR TCHES 2024.
> https://www.cs.yale.edu/homes/piskac/papers/2024-TCHES.pdf

This repo reproduces the core idea end-to-end on `FakeLima`, a simulated
IBM backend that exposes real calibrated Drag/GaussianSquare pulse
parameters without needing hardware access.

## Attack pipeline

**Stage 1 — Signature extraction** (`src/pulse_signatures.py`)
Compile each basis gate in isolation (`X`, `SX`, `CX(0,1)`, `CX(1,0)`) on
`FakeLima`, pull the resulting pulse schedule, and sample the *squared*
pulse envelope amplitude at fixed intervals (`dt = 32`). This gives a
short, known "signature" trace per gate — the building blocks the attack
matches against.

**Stage 2 — Circuit reconstruction via ILP** (`src/reconstruct_circuit.py`)
Given an observed trace `v` (the "victim"), set up a binary decision
variable for every (gate, qubit, candidate start time) triple. Each
variable's signature, if active, contributes to the predicted trace at
every time step it overlaps. The model minimizes the L1 residual between
the observed trace and the trace predicted by the chosen gate placement —
essentially matching-pursuit sparse recovery, formulated as a MILP so it
can also enforce hardware constraints (e.g. at most one gate in flight per
channel at a time). The optimal solution's binary variables are read back
out as a reconstructed `QuantumCircuit`.

```
observed trace  v[i]
                 │
                 ▼
   ┌─────────────────────────────┐
   │ minimize Σ|v[i] - Σ(active  │
   │  gate signatures at i)|     │   ← Gurobi MILP
   └─────────────────────────────┘
                 │
                 ▼
     recovered gate sequence → QuantumCircuit
```

## Repo layout

```
.
├── src/
│   ├── pulse_signatures.py      # Stage 1: build per-gate amplitude signatures
│   ├── reconstruct_circuit.py   # Stage 2: MILP-based circuit reconstruction
│   └── plot_signatures.py       # generates the figures below from data/signatures.json
├── notebooks/
│   ├── 01_pulse_signature_extraction.ipynb   # original exploratory notebook
│   └── 02_circuit_reconstruction_ilp.ipynb   # original ILP notebook
├── data/                        # extracted signatures (generated, see below)
├── figures/                     # generated plots, referenced in Results below
├── requirements.txt
└── README.md
```

The `notebooks/` versions are the original exploratory work (kept for
narrative/results); `src/` holds the cleaned-up, reusable functions
extracted from them.

## Running it

```bash
pip install -r requirements.txt

# Stage 1: build the gate signature dictionary
python src/pulse_signatures.py --out data/signatures.json

# Stage 2: reconstruct the circuit that produced the example trace
# (requires a Gurobi license — free academic licenses are available)
python src/reconstruct_circuit.py --signatures data/signatures.json
```

## Results (2-qubit proof of concept)

On the example victim trace (a `CX(0,1)` circuit sampled at 101 points),
the ILP recovers the exact gate and start time with zero residual.

![Victim trace](figures/victim_trace.png)

The `CX(0,1)` vs `CX(1,0)` signatures are measurably different in both
shape and duration (43 vs 48 non-zero samples) because IBM backends
implement control and target roles asymmetrically — this asymmetry is
what lets the attack distinguish gate *direction*, not just gate *type*,
from the power trace alone.

![CX direction comparison](figures/cx_direction_comparison.png)

The single-qubit `X`/`SX` signatures are shorter and cleanly separable
from the CX signatures, which is what keeps the MILP well-posed:

![Single-qubit gate signatures](figures/single_qubit_signatures.png)

Regenerate these from a fresh signature run with:

```bash
python src/plot_signatures.py --signatures data/signatures.json --outdir figures
```

## Limitations / next steps

- This proof of concept only distinguishes a small basis gate set (`X`,
  `SX`, `CX` in both directions) on 2 qubits. The extended version of this
  project scales the signature dictionary and MILP to 3+ qubit circuits
  and larger gate sets.
- Signatures are extracted from simulated (`FakeLima`) noise-free pulse
  schedules; a real trace would include electrical noise, requiring the
  matching objective to be more tolerant (e.g. weighted L1/L2, or a
  correlation-based pre-filter before the MILP).
- The MILP scales combinatorially with trace length and gate-set size;
  for larger circuits a heuristic (e.g. greedy matching pursuit) may be
  needed as a pre-solver or fallback.

## Citation

If you build on this, please also cite the original paper this work
starts from:

```
Y. Xu, et al., "Exploration of Power Side-Channel Vulnerabilities in
Quantum Computer Controllers," IACR Transactions on Cryptographic
Hardware and Embedded Systems, 2024.
```
