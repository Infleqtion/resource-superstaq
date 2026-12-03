"""Expose logical wire lifetimes before resource injection or PPM rewriting."""

from __future__ import annotations

import cirq


def separate_qubit_lifetimes(circuit: cirq.AbstractCircuit) -> cirq.Circuit:
    """Move each post-measurement reset and subsequent uses onto a fresh logical wire.

    Moments, measurements, tags and classical controls are retained. Reset-only input
    preparations stay on their original wires; conditional resets do not start a lifetime.
    Run after decomposing composite operations and before resource-state injection. This
    pass does not allocate physical qubits or move measurements to the end of the circuit.
    """
    active = {q: q for q in circuit.all_qubits()}
    used = set(active)
    measured: set[cirq.Qid] = set()
    moments = []
    next_id = 0
    for moment in circuit:
        operations = []
        for operation in moment:
            if not operation.classical_controls and isinstance(
                operation.untagged.gate, cirq.ResetChannel
            ):
                for qubit in operation.qubits:
                    if qubit not in measured:
                        continue
                    while True:
                        name = f"RESET_{next_id}"
                        next_id += 1
                        fresh = (
                            cirq.NamedQubit(name)
                            if qubit.dimension == 2
                            else cirq.NamedQid(name, dimension=qubit.dimension)
                        )
                        if fresh not in used:
                            break
                    used.add(fresh)
                    active[qubit] = fresh
                    measured.remove(qubit)
            operations.append(operation.with_qubits(*(active[q] for q in operation.qubits)))
            if cirq.is_measurement(operation):
                measured.update(operation.qubits)
        moments.append(cirq.Moment(operations))
    return cirq.Circuit(moments)
