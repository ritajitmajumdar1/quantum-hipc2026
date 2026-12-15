"""Plumbing for the HiPC hands-on notebook.

The ideas (surrogates, the band search, recovery) are written out in the notebook
itself. This file hides set-up code (building QAOA circuits, configuring the
compiler) and the MinLA heuristic, which the notebook uses as a black box.
"""

from __future__ import annotations

import math

import numpy as np
import networkx as nx

from qiskit import QuantumCircuit
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler import PassManager, generate_preset_pass_manager
from qiskit.transpiler.passes import BasisTranslator, UnrollCustomDefinitions, VF2PostLayout
from qiskit.transpiler.passes.routing.commuting_2q_gate_routing import SwapStrategy

from qopt_best_practices.circuit_library import annotated_qaoa_ansatz
from qopt_best_practices.qubit_mapping import SAMapper
from qopt_best_practices.transpilation import (
    AnnotatedCommuting2qGateRouter,
    AnnotatedPrepareCostLayer,
    AnnotatedSwapToFinalMapping,
    SynthesizeAndSimplifyCostLayer,
    UnrollBoxes,
)


# ----------------------------------------------------------------------------------
# MinLA ordering (used as a black box in the notebook)
# ----------------------------------------------------------------------------------
def minla_order(graph: nx.Graph, edges: np.ndarray, moves_per_vertex: int = 1000, seed: int = 0) -> np.ndarray:
    """Heuristic MinLA: spectral start, then simulated annealing on pairwise swaps.

    Returns the vertex order (order[i] = vertex at place i). moves_per_vertex=0 gives
    the spectral start alone.
    """
    n = graph.number_of_nodes()
    adj = nx.to_numpy_array(graph, nodelist=range(n), weight=None)
    fiedler = np.linalg.eigh(np.diag(adj.sum(axis=1)) - adj)[1][:, 1]
    pos = np.empty(n, dtype=int)
    pos[np.argsort(fiedler)] = np.arange(n)       # pos[v] = place of vertex v
    nbrs = [np.flatnonzero(adj[v]) for v in range(n)]

    def swap_change(u, v):          # change in total distance if u and v swap places
        nu, nv = nbrs[u][nbrs[u] != v], nbrs[v][nbrs[v] != u]
        return (np.abs(pos[v] - pos[nu]).sum() - np.abs(pos[u] - pos[nu]).sum()
                + np.abs(pos[u] - pos[nv]).sum() - np.abs(pos[v] - pos[nv]).sum())

    rng = np.random.default_rng(seed)
    total = int(np.abs(pos[edges[:, 0]] - pos[edges[:, 1]]).sum())
    best_total, best_pos = total, pos.copy()
    moves, start_temperature = moves_per_vertex * n, total / len(edges)
    for step in range(moves):
        u, v = rng.choice(n, size=2, replace=False)
        change = swap_change(u, v)
        temperature = start_temperature * 1e-3 ** (step / moves)
        if change <= 0 or rng.random() < math.exp(-change / temperature):
            pos[u], pos[v] = pos[v], pos[u]
            total += change
            if total < best_total:
                best_total, best_pos = total, pos.copy()
    return np.argsort(best_pos)


# ----------------------------------------------------------------------------------
# MaxCut basics
# ----------------------------------------------------------------------------------
def maxcut_operator(graph: nx.Graph, n: int) -> SparsePauliOp:
    """H = 1/2 * sum over edges of Z_u Z_v. Lower energy = more edges cut."""
    return SparsePauliOp.from_sparse_list(
        [("ZZ", [u, v], 0.5) for u, v in graph.edges], num_qubits=n
    )


def cut_sizes(bits: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Cut size of every row of a 0/1 array of shape (samples, n)."""
    bits = np.atleast_2d(bits)
    return (bits[:, edges[:, 0]] != bits[:, edges[:, 1]]).sum(axis=1)


def adjacency(n: int, edges: np.ndarray) -> np.ndarray:
    A = np.zeros((n, n), dtype=int)
    A[edges[:, 0], edges[:, 1]] = 1
    return A + A.T


# ----------------------------------------------------------------------------------
# Circuits and compilation
# ----------------------------------------------------------------------------------
def two_qubit_depth(circuit: QuantumCircuit) -> int:
    return circuit.depth(lambda instruction: instruction.operation.num_qubits == 2)


def two_qubit_count(circuit: QuantumCircuit) -> int:
    return sum(instruction.operation.num_qubits == 2 for instruction in circuit.data)


def plain_qaoa_circuit(graph: nx.Graph, n: int, beta: float, gamma: float) -> QuantumCircuit:
    """Textbook depth-1 QAOA: H on all qubits, one RZZ per edge, one RX per qubit."""
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for u, v in graph.edges:
        qc.rzz(gamma, u, v)     # exp(-i gamma/2 Z_u Z_v), matching H = 1/2 sum ZZ
    qc.rx(2 * beta, range(n))
    return qc


def coupling_degrees(target) -> np.ndarray:
    """Number of neighbours of each physical qubit on the device."""
    graph = nx.Graph()
    graph.add_nodes_from(range(target.num_qubits))
    graph.add_edges_from(target.build_coupling_map().get_edges())
    return np.array([d for _, d in graph.degree()])


def _remove_pass(flow, pass_type) -> None:
    if hasattr(flow, "tasks"):
        flow.tasks = tuple(task for task in flow.tasks if not isinstance(task, pass_type))
        for task in flow.tasks:
            _remove_pass(task, pass_type)


def qaoa_pass_manager(target, n: int, search: bool = True) -> PassManager:
    """qopt-best-practices QAOA pass manager: line SWAP strategy + Qiskit level 3.

    With search=True we skip VF2PostLayout. It only moves the finished circuit onto
    less noisy qubits, never changes depth, and is the slowest pass at this size.
    """
    swap_strategy = SwapStrategy.from_line(range(n))
    edge_coloring = {(i, i + 1): i % 2 for i in range(n - 1)}
    pm = generate_preset_pass_manager(optimization_level=3, target=target, seed_transpiler=123)
    pm.pre_init = PassManager([
        AnnotatedPrepareCostLayer(),
        AnnotatedCommuting2qGateRouter(swap_strategy, edge_coloring),
        AnnotatedSwapToFinalMapping(),
        SynthesizeAndSimplifyCostLayer(basis_gates=["x", "cx", "sx", "rz", "id"]),
        UnrollBoxes(),
    ])
    pm.post_init = PassManager([
        UnrollCustomDefinitions(SessionEquivalenceLibrary, basis_gates=target.operation_names,
                                min_qubits=3),
        BasisTranslator(SessionEquivalenceLibrary, target_basis=target.operation_names,
                        min_qubits=3),
    ])
    if search:
        for stage in ("routing", "optimization"):
            flow = getattr(pm, stage).to_flow_controller()
            _remove_pass(flow, VF2PostLayout)
            setattr(pm, stage, PassManager(list(flow.tasks)))
    return pm


def sa_mapping(graph: nx.Graph, n: int, seeds=range(5)) -> dict:
    """SAMapper: place vertices on a line of qubits so the line SWAP strategy needs
    as few SWAP layers as possible. Simulated annealing; keep the best seed."""
    swap_strategy, best = SwapStrategy.from_line(range(n)), None
    for seed in seeds:
        _, candidate, result = SAMapper(seed=seed).remap_graph(maxcut_operator(graph, n),
                                                               swap_strategy)
        if best is None or result.objective_value < best[1]:
            best = ({int(a): int(b) for a, b in candidate.items()}, result.objective_value)
    return best[0]


def compile_problem_aware(graph: nx.Graph, n: int, target, mapping: dict | None = None,
                          search: bool = True) -> dict:
    """Compile depth-1 QAOA for `graph` with SAMapper + the qopt QAOA pass manager."""
    if mapping is None:
        mapping = sa_mapping(graph, n)
    ansatz = annotated_qaoa_ansatz(maxcut_operator(nx.relabel_nodes(graph, mapping), n), reps=1)
    circuit = qaoa_pass_manager(target, n, search).run(ansatz)
    return {"mapping": mapping, "circuit": circuit, "depth": two_qubit_depth(circuit),
            "edges": graph.number_of_edges()}
