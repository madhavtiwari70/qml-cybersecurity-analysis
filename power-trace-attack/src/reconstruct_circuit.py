"""
reconstruct_circuit.py
-----------------------
Stage 2 of the power-trace attack: given an unknown/victim amplitude trace
`v` and the per-gate signatures from pulse_signatures.py, solve a mixed
integer program (Gurobi) that decides, at every sampled time step, which
gate (if any) was executed on which qubit. The objective minimizes the L1
residual between the victim trace and the trace predicted by the chosen
gate placement, which recovers the most likely gate sequence.

Decision variables (all binary, one per candidate start time i):
    a_i : X  gate starts on qubit 0 at step i
    b_i : SX gate starts on qubit 0 at step i
    c_i : X  gate starts on qubit 1 at step i
    d_i : SX gate starts on qubit 1 at step i
    e_i : CX(0,1) starts at step i
    f_i : CX(1,0) starts at step i

Each variable's signature is convolved against the trace: a gate started at
step i contributes its own signature (offset by i) to every later time
step it overlaps. The residual ep[i] = v[i] - (sum of all active gate
contributions at step i) is driven to zero by minimizing sum(|ep[i]|).

Requires a Gurobi license (a free academic/trial license works for
problems this size). See https://www.gurobi.com/academia/.

Usage:
    python src/reconstruct_circuit.py --signatures data/signatures.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import gurobipy as gp
from gurobipy import GRB
from qiskit import QuantumCircuit

# Gate signature durations (number of sampled steps each occupies), matching
# the lengths produced by pulse_signatures.build_signatures().
X_SX_LEN = 5      # single-qubit gates: 5 steps of nonzero signature (index 0..4)
CXO_LEN = 43       # CX(0,1)
CXL_LEN = 48       # CX(1,0)


def load_signatures(path: str) -> dict:
    with open(path) as f:
        raw = json.load(f)
    # JSON dict keys come back as strings; restore int keys for the per-channel traces
    for key in ("v_x_c1", "v_x_c2", "v_sx_c1", "v_sx_c2"):
        raw[key] = {int(k): val for k, val in raw[key].items()}
    return raw


def reconstruct(v, v_x_c1, v_sx_c1, v_x_c2, v_sx_c2, v_cxo, v_cxl):
    """Solve the MILP and return (a_vals, b_vals, c_vals, d_vals, e_vals, f_vals)
    — binary activation vectors for X0, SX0, X1, SX1, CX(0,1), CX(1,0)."""
    n = len(v)
    model = gp.Model("PowerAttack")
    model.Params.OutputFlag = 1

    def make_vars(prefix, n_active, tail_zeros):
        vs = [model.addVar(vtype=GRB.BINARY, name=f"{prefix}{i}") for i in range(n_active)]
        return vs + [0] * tail_zeros

    # Candidate start steps for single-qubit gates run the full length of the
    # trace minus the tail needed for the gate to finish; CX gates are bounded
    # by their much longer signature length.
    n_1q = n - X_SX_LEN
    n_cxo = n - CXO_LEN + 1 if n > CXO_LEN else 1
    n_cxl = n - CXL_LEN + 1 if n > CXL_LEN else 1

    a = make_vars("a", n_1q + 1, n - (n_1q + 1))
    b = make_vars("b", n_1q + 1, n - (n_1q + 1))
    c = make_vars("c", n_1q + 1, n - (n_1q + 1))
    d = make_vars("d", n_1q + 1, n - (n_1q + 1))
    e = make_vars("e", n_cxo, n - n_cxo)
    f = make_vars("f", n_cxl, n - n_cxl)

    ep = [0] * n
    for i in range(n):
        ep[i] = v[i]
        for j in range(min(i + 1, X_SX_LEN)):
            k = i - j
            ep[i] -= (a[k] * v_x_c1[j] + b[k] * v_sx_c1[j]
                      + c[k] * v_x_c2[j] + d[k] * v_sx_c2[j])
        for k in range(min(i + 1, CXO_LEN)):
            ep[i] -= e[i - k] * v_cxo[k]
        for l in range(min(i + 1, CXL_LEN)):
            ep[i] -= f[i - l] * v_cxl[l]

    e_abs = [model.addVar(name=f"ep_abs{i}") for i in range(n)]
    for i in range(n):
        model.addConstr(e_abs[i] >= ep[i])
        model.addConstr(e_abs[i] >= -ep[i])

    # At most one gate may be "in flight" on a given channel pair at a time.
    for i in range(n):
        eca = sum(a[i - j] + b[i - j] for j in range(min(i + 1, X_SX_LEN)))
        eca += sum(e[i - k] for k in range(min(i + 1, CXO_LEN)))
        model.addConstr(eca <= 1, name=f"channel_ab_e_{i}")

        ecc = sum(c[i - j] + d[i - j] for j in range(min(i + 1, X_SX_LEN)))
        ecc += sum(f[i - l] for l in range(min(i + 1, CXL_LEN)))
        model.addConstr(ecc <= 1, name=f"channel_cd_f_{i}")

    model.setObjective(gp.quicksum(e_abs), GRB.MINIMIZE)
    model.optimize()

    def extract(x):
        try:
            return int(round(x.X))
        except AttributeError:
            return int(x)

    return tuple(
        [extract(x) for x in group] for group in (a, b, c, d, e, f)
    )


def gates_to_circuit(n_steps, a_vals, b_vals, c_vals, d_vals, e_vals, f_vals) -> QuantumCircuit:
    circ = QuantumCircuit(2)
    for i in range(n_steps):
        if a_vals[i]:
            circ.x(0)
        if b_vals[i]:
            circ.sx(0)
        if c_vals[i]:
            circ.x(1)
        if d_vals[i]:
            circ.sx(1)
        if e_vals[i]:
            circ.cx(0, 1)
        if f_vals[i]:
            circ.cx(1, 0)
    return circ


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signatures", default="data/signatures.json")
    args = parser.parse_args()

    sig = load_signatures(args.signatures)
    a_vals, b_vals, c_vals, d_vals, e_vals, f_vals = reconstruct(
        sig["v_victim"], sig["v_x_c1"], sig["v_sx_c1"],
        sig["v_x_c2"], sig["v_sx_c2"], sig["v_cxo"], sig["v_cxl"],
    )
    circ = gates_to_circuit(len(sig["v_victim"]), a_vals, b_vals, c_vals, d_vals, e_vals, f_vals)
    print(circ.draw())


if __name__ == "__main__":
    main()
