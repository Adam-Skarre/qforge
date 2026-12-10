"""Regenerate every figure in docs/figures from scratch.

    python examples/make_figures.py          # ~1 minute on a laptop

All data is computed by qforge at run time; nothing is hard-coded.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qforge import DensityMatrixSimulator, NoiseModel, Statevector
from qforge.algorithms.error_correction import average_logical_infidelity
from qforge.algorithms.grover import (
    grover_circuit,
    optimal_iterations,
    success_probability,
)
from qforge.algorithms.hamiltonian_simulation import transverse_field_ising, trotter_error
from qforge.algorithms.qaoa import (
    cut_values,
    interp_schedule,
    qaoa_expectation,
    random_regular_graph,
)
from qforge.algorithms.shor import order_finding_circuit
from qforge.algorithms.vqe import VQE, uccsd_ansatz
from qforge.chemistry import h2

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"

# Validated categorical palette (first three slots pass all-pairs CVD checks),
# a single-hue blue ramp for ordered values, and recessive text/grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0e3d7e"]   # ordinal, light -> dark
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.labelcolor": INK2, "axes.edgecolor": "#bdbdbd",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "lines.linewidth": 2, "lines.markersize": 6,
    "legend.frameon": False, "savefig.dpi": 160,
})


def label_end(ax, x, y, text, color=INK, dx=6, dy=0, ha="left"):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", color=color,
                fontsize=9.5, va="center", ha=ha)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


# --------------------------------------------------------------------- Grover
def fig_grover():
    n, marked = 6, [42]
    N = 2 ** n
    ks = np.arange(0, 3 * optimal_iterations(N, 1) + 2)
    sim = [Statevector.from_circuit(grover_circuit(marked, n, k, measure=False)).probabilities()[42]
           for k in ks]
    theory = [success_probability(N, 1, k) for k in np.linspace(0, ks[-1], 400)]

    # noisy version (4 qubits keeps the density matrix tiny): depolarizing after every gate
    n2, m2 = 4, [11]
    ks2 = np.arange(0, 3 * optimal_iterations(16, 1) + 2)
    noisy = {}
    for p in (0.0, 0.005, 0.02, 0.05):
        sim2 = DensityMatrixSimulator(NoiseModel.depolarizing(p, p2=p))
        noisy[p] = [sim2.evolve(grover_circuit(m2, n2, k, measure=False)).probabilities()[11] for k in ks2]

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"wspace": 0.28})
    a.plot(np.linspace(0, ks[-1], 400), theory, color=BLUE, lw=1.5, label="sin²((2k+1)θ)")
    a.plot(ks, sim, "o", color=BLUE, mfc="white", mew=1.8, ms=7, label="simulated")
    k_opt = optimal_iterations(N, 1)
    a.axvline(k_opt, color=INK2, lw=1, ls=":")
    a.annotate(f"k* = {k_opt}", (k_opt, 0.12), xytext=(5, 0), textcoords="offset points",
               color=INK2, fontsize=9, ha="left")
    a.set(title="Grover search, N = 64, one marked item", xlabel="Grover iterations k",
          ylabel="P(measure marked item)", ylim=(-0.03, 1.05))
    a.legend(loc="upper right", fontsize=9, bbox_to_anchor=(0.8, 1.0))

    nudge = {0.0: 0, 0.005: 0, 0.02: 6, 0.05: -6}
    for color, (p, ys) in zip(reversed(RAMP), noisy.items(), strict=True):
        b.plot(ks2, ys, "-o", color=color, ms=4)
        label_end(b, ks2[-1], ys[-1], "noiseless" if p == 0 else f"p = {p}", dy=nudge[p])
    b.set(title="Same algorithm under depolarizing noise, N = 16", xlabel="Grover iterations k",
          ylabel="P(measure marked item)", ylim=(-0.03, 1.05), xlim=(-0.3, ks2[-1] + 2.6))
    save(fig, "grover.png")


# ---------------------------------------------------------------------- Shor
def fig_shor():
    a, N = 2, 21
    qc = order_finding_circuit(a, N)
    t = qc.num_qubits - N.bit_length()
    dist = Statevector.from_circuit(qc).probabilities(list(range(t)))
    x = np.arange(dist.size)
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    ax.vlines(x, 0, dist, color=BLUE, lw=1.2)
    r = 6
    for k in range(r):
        peak = k * 2 ** t / r
        j = int(round(peak))
        ax.annotate(f"{k}/{r}", (j, dist[j]), xytext=(0, 5), textcoords="offset points",
                    ha="center", fontsize=9.5, color=INK)
    ax.set(title=f"Shor order finding for a = {a}, N = {N}: counting-register distribution "
                 f"({qc.num_qubits} qubits)",
           xlabel=f"measured integer m  (0 … $2^{{{t}}}$ − 1)", ylabel="probability",
           xlim=(-10, dist.size + 10),
           ylim=(0, dist.max() * 1.18))
    ax.text(0.99, 0.95, "peaks at m ≈ (k/r)·$2^t$  →  continued fractions give r = 6\n"
                        "gcd($2^3$ ± 1, 21) = 7, 3", transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, color=INK2)
    save(fig, "shor.png")


# ----------------------------------------------------------- H2 dissociation
def fig_h2():
    bonds = np.round(np.concatenate([np.arange(0.3, 1.0, 0.05), np.arange(1.0, 3.01, 0.1)]), 3)
    build, k = uccsd_ansatz(4, 2)
    hf, fci, vqe = [], [], []
    for R in bonds:
        mol = h2(float(R))
        hf.append(mol.hartree_fock.energy)
        fci.append(mol.fci_energy())
        vqe.append(VQE(mol.qubit_hamiltonian, build, k).run().energy)
    hf, fci, vqe = map(np.array, (hf, fci, vqe))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"wspace": 0.3,
                                                                       "width_ratios": [1.35, 1]})
    a.plot(bonds, hf, color=ORANGE, label="Hartree–Fock")
    a.plot(bonds, fci, color=BLUE, label="exact (full CI)")
    a.plot(bonds[::2], vqe[::2], "o", color=AQUA, mfc="white", mew=1.8, ms=6.5, label="VQE (UCCSD ansatz)")
    i_hf = int(np.argmin(np.abs(bonds - 2.2)))
    label_end(a, bonds[i_hf], hf[i_hf], "Hartree–Fock", dx=-8, dy=8, ha="right")
    label_end(a, bonds[-1], fci[-1], "exact (full CI)", dx=0, dy=12, ha="right")
    a.set(title="H₂ dissociation curve (STO-3G)", xlabel="bond length (Å)",
          ylabel="energy (hartree)", ylim=(-1.16, -0.55))
    a.legend(loc="lower right", fontsize=9)

    b.semilogy(bonds, np.abs(vqe - fci) + 1e-16, "o-", color=AQUA, ms=4, label="|VQE − exact|")
    b.semilogy(bonds, hf - fci, color=ORANGE, label="HF − exact (correlation energy)")
    b.axhline(1.6e-3, color=INK2, lw=1, ls="--")
    b.annotate("chemical accuracy (1.6 mHa)", (0.3, 1.6e-3), xytext=(0, -12), textcoords="offset points",
               fontsize=9, color=INK2)
    b.set(title="Error vs exact diagonalisation", xlabel="bond length (Å)", ylabel="hartree",
          ylim=(1e-16, 1))
    b.legend(loc="center right", fontsize=9)
    save(fig, "h2_dissociation.png")


# ---------------------------------------------------------------------- QAOA
def fig_qaoa():
    g = random_regular_graph(10, 3, seed=7)
    costs = cut_values(g)
    gammas = np.linspace(0, np.pi, 121)
    betas = np.linspace(0, np.pi / 2, 61)
    land = np.array([[qaoa_expectation(g, [gm], [bt], costs) for gm in gammas] for bt in betas])
    land /= costs.max()

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"wspace": 0.42})
    im = a.imshow(land, origin="lower", aspect="auto", cmap="Blues",
                  extent=[gammas[0], gammas[-1], betas[0], betas[-1]])
    i, j = np.unravel_index(np.argmax(land), land.shape)
    a.plot(gammas[j], betas[i], "o", color=ORANGE, mec="white", mew=1.5, ms=8)
    a.annotate(f"max ⟨C⟩/C_max = {land.max():.3f}", (gammas[j], betas[i]), xytext=(8, 8),
               textcoords="offset points", fontsize=9, color=INK)
    a.grid(False)
    a.set(title="p = 1 landscape, 10-node 3-regular graph", xlabel="γ", ylabel="β")
    cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
    cb.set_label("⟨C⟩ / C_max", color=INK2)
    cb.outline.set_visible(False)

    ratios, popt = [], []
    for seed in range(5):
        res = interp_schedule(random_regular_graph(12, 3, seed=seed), 6, seed=seed)
        ratios.append([r.approximation_ratio for r in res])
        popt.append([r.optimal_probability for r in res])
    ps = np.arange(1, 7)
    ratios, popt = np.array(ratios), np.array(popt)
    b.plot(ps, ratios.mean(0), "-o", color=BLUE)
    b.plot(ps, popt.mean(0), "-o", color=ORANGE)
    label_end(b, ps[-1], ratios.mean(0)[-1], "⟨C⟩ / C_max")
    label_end(b, ps[-1], popt.mean(0)[-1], "P(optimal cut)")
    b.axhline(0.6924, color=INK2, lw=1, ls=":")
    b.annotate("Farhi et al. p = 1 bound (0.6924)", (1, 0.6924), xytext=(0, -12), textcoords="offset points",
               fontsize=9, color=INK2)
    b.set(title="Deeper QAOA, INTERP warm starts (5 graphs, n = 12)", xlabel="QAOA depth p",
          ylabel="mean over graphs", ylim=(0, 1.05), xlim=(0.7, 7.6))
    save(fig, "qaoa.png")


# ----------------------------------------------------------- error correction
def fig_qec():
    ps = np.logspace(-3.3, -0.55, 18)
    bare = 2 * ps / 3
    rep = np.array([average_logical_infidelity("repetition3", p) for p in ps])
    shor = np.array([average_logical_infidelity("shor9", p) for p in ps])
    cross = np.flatnonzero(np.diff(np.sign(shor - bare)))[0]
    # linear interpolation in log space for the pseudo-threshold
    lx, ly1, ly2 = np.log(ps[cross:cross + 2]), np.log(shor[cross:cross + 2]), np.log(bare[cross:cross + 2])
    d1, d2 = ly1[1] - ly1[0], ly2[1] - ly2[0]
    xt = lx[0] + (ly2[0] - ly1[0]) / (d1 - d2) * (lx[1] - lx[0])
    p_th = float(np.exp(xt))

    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    ax.loglog(ps, rep, "-o", color=ORANGE, ms=4, label="3-qubit repetition code")
    ax.loglog(ps, bare, color=INK2, lw=1.5, ls="--", label="unencoded qubit (2p/3)")
    ax.loglog(ps, shor, "-o", color=BLUE, ms=4, label="Shor [[9,1,3]] code")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.axvline(p_th, color=INK2, lw=1, ls=":")
    ax.annotate(f"pseudo-threshold\np ≈ {p_th:.3f}", (p_th, 2e-6), xytext=(-6, 0), textcoords="offset points",
                ha="right", fontsize=9, color=INK2)
    ax.set(title="Logical vs physical error, i.i.d. depolarizing noise (exact)",
           xlabel="physical error probability p", ylabel="logical infidelity (avg. over states)")
    save(fig, "qec.png")
    return p_th


# ------------------------------------------------------------------- Trotter
def fig_trotter():
    H = transverse_field_ising(8, J=1.0, h=0.7)
    psi0 = Statevector.zero(8)
    steps = np.array([2, 4, 8, 16, 32, 64])
    e1 = [trotter_error(H, 2.0, int(s), 1, psi0) for s in steps]
    e2 = [trotter_error(H, 2.0, int(s), 2, psi0) for s in steps]
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    ax.loglog(steps, e1, "-o", color=BLUE)
    ax.loglog(steps, e2, "-o", color=ORANGE)
    s1 = np.polyfit(np.log(steps[2:]), np.log(e1[2:]), 1)[0]
    s2 = np.polyfit(np.log(steps[2:]), np.log(e2[2:]), 1)[0]
    label_end(ax, steps[-1], e1[-1], f"1st order (slope {s1:.2f})")
    label_end(ax, steps[-1], e2[-1], f"2nd order (slope {s2:.2f})")
    ax.set(title="Trotter error, 8-spin transverse-field Ising, t = 2",
           xlabel="Trotter steps", ylabel="‖ψ_Trotter − ψ_exact‖", xlim=(1.6, 400))
    save(fig, "trotter.png")


# ---------------------------------------------------------------- benchmark
def fig_benchmark():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "results.json"
    if not path.exists():
        print("skip benchmark figure (run benchmarks/benchmark.py first)")
        return
    rows = json.loads(path.read_text())
    n = np.array([r["qubits"] for r in rows])
    ours = np.array([r["qforge_s"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    ax.semilogy(n, ours * 1e3, "-o", color=BLUE)
    label_end(ax, n[-1], ours[-1] * 1e3, "qforge", dy=-8)
    if "qiskit_s" in rows[0]:
        theirs = np.array([r["qiskit_s"] for r in rows])
        ax.semilogy(n, theirs * 1e3, "-o", color=ORANGE)
        label_end(ax, n[-1], theirs[-1] * 1e3, "Qiskit Statevector", dy=8)
    ax.set_xticks(n)
    ax.set(title="Wall-clock time, 6-layer random circuit", xlabel="qubits",
           ylabel="milliseconds (best of runs)", xlim=(n[0] - 0.5, n[-1] + 4.5))
    save(fig, "benchmark.png")


if __name__ == "__main__":
    which = set(sys.argv[1:])
    jobs = {"grover": fig_grover, "shor": fig_shor, "h2": fig_h2, "qaoa": fig_qaoa, "qec": fig_qec,
            "trotter": fig_trotter, "benchmark": fig_benchmark}
    for name, fn in jobs.items():
        if not which or name in which:
            out = fn()
            if out is not None:
                print(f"  {name}: {out}")
