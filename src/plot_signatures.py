"""
plot_signatures.py
--------------------
Generates the figures used in the README from the signature dictionary
produced by pulse_signatures.py.

Usage:
    python src/plot_signatures.py --signatures data/signatures.json --outdir figures
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt

DT_STEP = 32


def plot_victim_trace(v, outpath):
    t = [i * DT_STEP for i in range(len(v))]
    plt.figure(figsize=(10, 4))
    plt.plot(t, v, marker="o", markersize=3, linewidth=1)
    plt.title("Example victim trace: CX(0,1) circuit")
    plt.xlabel("time (dt)")
    plt.ylabel("amplitude$^2$")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def plot_cx_direction_comparison(v_cxo, v_cxl, outpath):
    t_o = [i * DT_STEP for i in range(len(v_cxo))]
    t_l = [i * DT_STEP for i in range(len(v_cxl))]
    plt.figure(figsize=(10, 4))
    plt.plot(t_o, v_cxo, marker="o", markersize=3, linewidth=1, label="CX(0,1)")
    plt.plot(t_l, v_cxl, marker="s", markersize=3, linewidth=1, label="CX(1,0)")
    plt.title("CX(0,1) vs CX(1,0): control/target asymmetry in the power trace")
    plt.xlabel("time (dt)")
    plt.ylabel("amplitude$^2$")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def plot_single_qubit_signatures(v_x_c1, v_sx_c1, v_x_c2, v_sx_c2, outpath):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    steps = sorted(int(k) for k in v_x_c1.keys())
    t = [i * DT_STEP for i in steps]

    axes[0].plot(t, [v_x_c1[str(i)] for i in steps], marker="o", label="X")
    axes[0].plot(t, [v_sx_c1[str(i)] for i in steps], marker="s", label="SX")
    axes[0].set_title("Qubit 0 signatures")
    axes[0].set_xlabel("time (dt)")
    axes[0].set_ylabel("amplitude$^2$")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, [v_x_c2[str(i)] for i in steps], marker="o", label="X")
    axes[1].plot(t, [v_sx_c2[str(i)] for i in steps], marker="s", label="SX")
    axes[1].set_title("Qubit 1 signatures")
    axes[1].set_xlabel("time (dt)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signatures", default="data/signatures.json")
    parser.add_argument("--outdir", default="figures")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    with open(args.signatures) as f:
        sig = json.load(f)

    plot_victim_trace(sig["v_victim"], os.path.join(args.outdir, "victim_trace.png"))
    plot_cx_direction_comparison(sig["v_cxo"], sig["v_cxl"], os.path.join(args.outdir, "cx_direction_comparison.png"))
    plot_single_qubit_signatures(
        sig["v_x_c1"], sig["v_sx_c1"], sig["v_x_c2"], sig["v_sx_c2"],
        os.path.join(args.outdir, "single_qubit_signatures.png"),
    )
    print(f"Wrote figures to {args.outdir}/")


if __name__ == "__main__":
    main()
