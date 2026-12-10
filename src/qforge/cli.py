"""Command-line demos: ``qforge factor 21``, ``qforge grover 10 --marked 123``, ..."""

from __future__ import annotations

import argparse
import time

import numpy as np


def _factor(args) -> None:
    from qforge.algorithms.shor import order_finding_circuit, shor_factor

    t0 = time.perf_counter()
    res = shor_factor(args.N, seed=args.seed)
    if res.classical_shortcut:
        print(f"{args.N} = {res.factors[0]} × {res.factors[1]}  (classical: {res.classical_shortcut})")
        return
    L = args.N.bit_length()
    for att in res.attempts:
        print(f"  a = {att.a:<3} measured {att.measurements[:6]} -> order r = {att.order}  [{att.note}]")
    if res.success:
        qc = order_finding_circuit(res.attempts[-1].a, args.N)
        print(f"{args.N} = {res.factors[0]} × {res.factors[1]}")
        print(f"  {qc.num_qubits} qubits ({2 * L} counting + {L} work), {qc.size} gates, "
              f"{time.perf_counter() - t0:.2f} s")
    else:
        print("no factor found; try another --seed")


def _grover(args) -> None:
    from qforge.algorithms.grover import grover_search

    marked = args.marked or [int(np.random.default_rng(args.seed).integers(2 ** args.qubits))]
    res = grover_search(marked, args.qubits, seed=args.seed)
    print(f"search space N = {2 ** args.qubits}, marked = {marked}")
    print(f"  {res.iterations} Grover iterations (classical expectation ≈ {2 ** args.qubits // 2} queries)")
    print(f"  P(success) = {res.success_probability:.4f}, most frequent outcome = {res.top_result}")


def _h2(args) -> None:
    from qforge.algorithms.vqe import VQE, uccsd_ansatz
    from qforge.chemistry import h2

    mol = h2(args.bond)
    build, k = uccsd_ansatz(4, 2)
    res = VQE(mol.qubit_hamiltonian, build, k).run()
    print(f"H2 / STO-3G at {args.bond} Å  ({len(mol.qubit_hamiltonian)} Pauli terms on 4 qubits)")
    print(f"  Hartree–Fock     {mol.hartree_fock.energy: .6f} Ha")
    print(f"  VQE (UCCSD)      {res.energy: .6f} Ha   ({res.num_evaluations} energy evaluations)")
    print(f"  exact (FCI)      {mol.fci_energy(): .6f} Ha")
    print(f"  |VQE - FCI|      {abs(res.energy - mol.fci_energy()):.2e} Ha  (chemical accuracy: 1.6e-03)")


def _maxcut(args) -> None:
    from qforge.algorithms.qaoa import interp_schedule, random_regular_graph

    g = random_regular_graph(args.nodes, 3, seed=args.seed)
    print(f"random 3-regular graph: {args.nodes} nodes, {len(g.edges)} edges")
    for r in interp_schedule(g, args.depth, seed=args.seed):
        print(f"  p = {r.p}:  <C>/C_max = {r.approximation_ratio:.4f}   "
              f"P(max cut) = {r.optimal_probability:.3f}")


def _draw(args) -> None:
    from qforge.algorithms import ghz, qft
    from qforge.algorithms.protocols import teleportation_circuit

    builders = {"qft": lambda: qft(args.qubits), "ghz": lambda: ghz(args.qubits),
                "teleport": teleportation_circuit}
    print(builders[args.circuit]().draw())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="qforge", description="Quantum algorithm demos.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("factor", help="factor an integer with Shor's algorithm")
    p.add_argument("N", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_factor)

    p = sub.add_parser("grover", help="unstructured search")
    p.add_argument("qubits", type=int)
    p.add_argument("--marked", type=int, nargs="*")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_grover)

    p = sub.add_parser("h2", help="H2 ground-state energy with VQE")
    p.add_argument("--bond", type=float, default=0.7414, help="bond length in ångström")
    p.set_defaults(func=_h2)

    p = sub.add_parser("maxcut", help="QAOA on a random 3-regular graph")
    p.add_argument("--nodes", type=int, default=12)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_maxcut)

    p = sub.add_parser("draw", help="print a circuit diagram")
    p.add_argument("circuit", choices=["qft", "ghz", "teleport"])
    p.add_argument("--qubits", type=int, default=4)
    p.set_defaults(func=_draw)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
