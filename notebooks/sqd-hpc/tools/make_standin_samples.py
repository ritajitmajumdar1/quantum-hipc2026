"""Classical stand-in for the QPU sampling step (Step 3 of the notebook).

Used ONLY when no QPU is reachable. It is not a hardware emulation; it exists so
that the HPC half of the tutorial receives bitstrings of the right shape and the
right kind of mess. Nothing here is tuned by hand: every noise parameter is read
off the fake backend's calibration snapshot for the transpiled circuit.

1. Ideal samples of the LUCJ state, made tractable by dropping its alpha-beta
   Jastrow term. Without that term the state factorizes into
   psi_alpha (x) psi_beta, and each factor lives in a C(24,8) = 735,471
   dimensional space -- seconds on a laptop. The full 48-qubit state would need
   C(24,8)^2 = 5.4e11 amplitudes.

2. Global depolarizing mixture: with probability F a shot is an ideal sample,
   otherwise a uniformly random 48-bit string. F is the one calibrated number:
   it is set so that `target_valid` of all shots have the right alpha/beta
   electron counts. The stored hardware runs of this workshop gave 12.5 % valid
   at 24 qubits (water dimer) and 8 % at 32 qubits (methane, 16 orbitals,
   828 two-qubit gates); 3 % for this 1,728-gate, 48-qubit circuit continues
   that trend and is an assumption, not a measurement. (Taking F as the
   product of the snapshot's gate fidelities instead gives F ~ 2e-4 and 0.2 %
   valid -- global depolarizing is far more pessimistic than real, local noise.)

3. Readout error: each measured bit flips with that physical qubit's
   snapshot readout error.

Output: one "<bitstring> <count>" per line in Qiskit bit order (character 0 is
qubit 47; qubits 0..23 are alpha, 24..47 beta) -- the same format as
`BitArray.get_counts()` for the real job.
"""

from __future__ import annotations

from math import comb

import ffsim
import numpy as np


def circuit_fidelity_and_readout(isa_circuit, backend):
    """Gate-error-only fidelity F, and the readout error of each classical bit."""
    target = backend.target
    log_f = 0.0
    readout = np.zeros(isa_circuit.num_clbits)
    for inst in isa_circuit.data:
        name = inst.operation.name
        qargs = tuple(isa_circuit.find_bit(q).index for q in inst.qubits)
        if name == "measure":
            err = target["measure"][qargs].error or 0.0
            readout[isa_circuit.find_bit(inst.clbits[0]).index] = err
            continue
        if name in ("barrier", "delay") or name not in target:
            continue
        props = target[name].get(qargs)
        if props is not None and props.error:
            log_f += np.log1p(-props.error)
    return float(np.exp(log_f)), readout


def make_counts(ucj_op, norb, nelec, isa_circuit, backend, shots=300_000,
                target_valid=0.03, seed=2026):
    rng = np.random.default_rng(seed)
    snapshot_fidelity, readout = circuit_fidelity_and_readout(isa_circuit, backend)

    vec = ffsim.hartree_fock_state(norb, (nelec[0], 0))
    vec = ffsim.apply_unitary(vec, ucj_op, norb=norb, nelec=(nelec[0], 0))
    prob = np.abs(vec) ** 2
    prob /= prob.sum()
    strs = np.asarray(
        ffsim.addresses_to_strings(np.arange(len(vec)), norb, (nelec[0], 0),
                                   bitstring_type=ffsim.BitstringType.INT),
        dtype=np.int64,
    )
    def sample_ideal(n):
        a = strs[rng.choice(len(vec), size=n, p=prob)]
        b = strs[rng.choice(len(vec), size=n, p=prob)]  # spin-balanced: same factor
        return (b << norb) | a

    def to_bits(ints):
        bits = ((ints[:, None] >> np.arange(2 * norb)) & 1).astype(np.int8)
        return bits ^ (rng.random(bits.shape) < readout[None, :]).astype(np.int8)

    def valid(bits):
        return (bits[:, :norb].sum(1) == nelec[0]) & (bits[:, norb:].sum(1) == nelec[1])

    # valid fraction of ideal-after-readout shots (measured) and of random shots (exact)
    v_ideal = valid(to_bits(sample_ideal(20_000))).mean()
    v_rand = (comb(norb, nelec[0]) / 2**norb) * (comb(norb, nelec[1]) / 2**norb)
    fidelity = float(np.clip((target_valid - v_rand) / (v_ideal - v_rand), 0.0, 1.0))

    n_ideal = rng.binomial(shots, fidelity)
    ideal = sample_ideal(n_ideal)
    scrambled = rng.integers(0, 1 << (2 * norb), size=shots - n_ideal, dtype=np.int64)
    ints = np.concatenate([ideal, scrambled])

    bits = to_bits(ints)
    ok = valid(bits)

    ints = (bits.astype(np.int64) << np.arange(2 * norb)).sum(1)
    vals, cnts = np.unique(ints, return_counts=True)
    counts = {format(int(v), f"0{2 * norb}b"): int(c) for v, c in zip(vals, cnts)}
    stats = dict(
        mixture_fidelity=fidelity,
        snapshot_gate_fidelity=snapshot_fidelity,
        median_readout_error=float(np.median(readout)),
        ideal_shots=int(n_ideal),
        valid_fraction=float(ok.mean()),
        reference_state_weight=float(prob.max()),
        distinct_bitstrings=len(counts),
    )
    return counts, stats
