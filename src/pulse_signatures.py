"""
pulse_signatures.py
--------------------
Stage 1 of the power-trace attack: build per-gate amplitude "signatures".

We compile single- and two-qubit basis gates (X, SX, CX in both directions)
for a fake IBM backend, pull the resulting pulse schedule, and sample the
squared pulse envelope amplitude at fixed time steps (one per dt = 32 units
of backend time). These per-gate amplitude curves are the dictionary of
"known signals" that Stage 2 (reconstruct_circuit.py) matches against an
unknown/victim power trace to recover which gates produced it.

This mirrors the methodology in Xu et al., "Exploration of Power Side-Channel
Vulnerabilities in Quantum Computer Controllers" (TCHES 2024):
https://www.cs.yale.edu/homes/piskac/papers/2024-TCHES.pdf

Usage:
    python src/pulse_signatures.py --out data/signatures.json
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from qiskit import QuantumCircuit, transpile, schedule as build_schedule
from qiskit.providers.fake_provider import FakeLima
from qiskit.pulse import Play, Drag, GaussianSquare

DT_STEP = 32  # sampling step, in backend `dt` units


def amplitude_at_time(instruction, t: int) -> float:
    """Return the squared pulse envelope amplitude of a scheduled
    instruction at absolute time `t`.

    Only `Play` instructions carry an envelope (`ShiftPhase`, etc. are
    phase-only and contribute nothing to a power trace). Drag and
    GaussianSquare are the two envelope shapes Qiskit's basis gates use
    on IBM fake backends; anything else contributes 0.
    """
    t0, inst_obj = instruction[0], instruction[1]

    if not isinstance(inst_obj, Play):
        return 0.0

    pulse = inst_obj.pulse
    dt_rel = t - t0
    if dt_rel < 0 or dt_rel > pulse.duration:
        return 0.0

    if isinstance(pulse, Drag):
        sigma, amp, beta = pulse.sigma, pulse.amp, getattr(pulse, "beta", 0)
        duration = pulse.duration
        gaussian = amp * math.exp(-0.5 * ((dt_rel - duration / 2) / sigma) ** 2)
        modulation = 1 + beta * math.sin(2 * math.pi * dt_rel / duration)
        return (gaussian * modulation) ** 2

    if isinstance(pulse, GaussianSquare):
        duration, sigma, width, amp = pulse.duration, pulse.sigma, pulse.width, pulse.amp
        edge_len = (duration - width) / 2
        if dt_rel < edge_len:
            envelope = math.exp(-0.5 * ((dt_rel - edge_len) / sigma) ** 2)
        elif dt_rel > edge_len + width:
            envelope = math.exp(-0.5 * ((dt_rel - (edge_len + width)) / sigma) ** 2)
        else:
            envelope = 1.0
        return (amp * envelope) ** 2

    return 0.0


def trace_of(schedule_instructions, n_steps: int) -> List[float]:
    """Sum amplitude-squared across all instructions at each sampled time step."""
    out = []
    for i in range(n_steps):
        t = i * DT_STEP
        out.append(sum(amplitude_at_time(inst, t) for inst in schedule_instructions))
    return out


def per_channel_trace(schedule_instructions, channel_index: int, n_steps: int) -> Dict[int, float]:
    """Amplitude-squared of a single scheduled instruction (one channel), by step index."""
    return {i: amplitude_at_time(schedule_instructions[channel_index], i * DT_STEP) for i in range(n_steps)}


@dataclass
class Signatures:
    """All per-gate signatures needed to seed the Stage 2 ILP."""
    v_victim: List[float] = field(default_factory=list)     # example "victim" trace (H-CX-H style circuit)
    v_x_c1: Dict[int, float] = field(default_factory=dict)   # X gate, qubit 0, per step
    v_x_c2: Dict[int, float] = field(default_factory=dict)   # X gate, qubit 1, per step
    v_sx_c1: Dict[int, float] = field(default_factory=dict)  # SX gate, qubit 0, per step
    v_sx_c2: Dict[int, float] = field(default_factory=dict)  # SX gate, qubit 1, per step
    v_cxo: List[float] = field(default_factory=list)         # CX(0,1) full trace
    v_cxl: List[float] = field(default_factory=list)         # CX(1,0) full trace


def build_signatures(backend=None) -> Signatures:
    backend = backend or FakeLima()
    sig = Signatures()

    # --- example victim-style trace (CX(0,1)) -----------------------------
    circ = QuantumCircuit(2)
    circ.cx(0, 1)
    sched = build_schedule(transpile(circ, backend), backend).instructions
    sig.v_victim = trace_of(sched, 101)

    # --- X gate signature, both qubits -------------------------------------
    circx = QuantumCircuit(2)
    circx.x(1)
    circx.x(0)
    schedx = build_schedule(transpile(circx, backend), backend).instructions
    sig.v_x_c1 = per_channel_trace(schedx, 0, 6)
    sig.v_x_c2 = per_channel_trace(schedx, 1, 6)

    # --- SX gate signature, both qubits -------------------------------------
    circsx = QuantumCircuit(2)
    circsx.sx(0)
    circsx.sx(1)
    schedsx = build_schedule(transpile(circsx, backend), backend).instructions
    sig.v_sx_c1 = per_channel_trace(schedsx, 0, 6)
    sig.v_sx_c2 = per_channel_trace(schedsx, 1, 6)

    # --- CX(0,1) full trace --------------------------------------------------
    circcxo = QuantumCircuit(2)
    circcxo.cx(0, 1)
    schedcxo = build_schedule(transpile(circcxo, backend), backend).instructions
    sig.v_cxo = trace_of(schedcxo, 44)

    # --- CX(1,0) full trace --------------------------------------------------
    circcxl = QuantumCircuit(2)
    circcxl.cx(1, 0)
    schedcxl = build_schedule(transpile(circcxl, backend), backend).instructions
    sig.v_cxl = trace_of(schedcxl, 49)

    return sig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/signatures.json", help="Where to write the signature dictionary")
    args = parser.parse_args()

    sig = build_signatures()
    with open(args.out, "w") as f:
        json.dump(sig.__dict__, f, indent=2)
    print(f"Wrote signatures to {args.out}")


if __name__ == "__main__":
    main()
