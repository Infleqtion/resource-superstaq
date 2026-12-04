from __future__ import annotations

import cirq

from resource_estimation.compile_gateset.ppm_compiler.metadata import PPMTag


def _as_movable_clifford(
    operation: cirq.Operation,
) -> cirq.SingleQubitCliffordGate | None:
    """Return an untagged, unconditional one-qubit Clifford in canonical form."""
    if (
        len(operation.qubits) != 1
        or operation.tags
        or operation.classical_controls
        or operation.gate is None
        or not cirq.has_unitary(operation)
        or not cirq.has_stabilizer_effect(operation)
    ):
        return None
    return cirq.SingleQubitCliffordGate.from_unitary(cirq.unitary(operation))


def _conjugate_pauli(
    pauli: cirq.Pauli, frame: cirq.SingleQubitCliffordGate
) -> tuple[cirq.Pauli, bool]:
    """Return ``frame**-1 * pauli * frame`` and whether its sign is negative."""
    inverse = frame**-1
    assert isinstance(inverse, cirq.SingleQubitCliffordGate)
    return inverse.pauli_tuple(pauli)


def _conjugate_pauli_measurement(
    operation: cirq.Operation,
    frames: dict[cirq.Qid, cirq.SingleQubitCliffordGate],
) -> cirq.Operation:
    uncontrolled = operation.without_classical_controls()
    untagged = uncontrolled.untagged
    gate = untagged.gate
    assert isinstance(gate, cirq.PauliMeasurementGate)

    observable = gate.observable()
    coefficient = observable.coefficient
    paulis: list[cirq.Pauli | cirq.IdentityGate] = []
    for qubit, pauli in zip(untagged.qubits, observable):
        frame = frames.get(qubit)
        if not isinstance(pauli, cirq.Pauli) or frame is None:
            paulis.append(pauli)
            continue
        conjugated, flip = _conjugate_pauli(pauli, frame)
        paulis.append(conjugated)
        if flip:
            coefficient *= -1

    translated = cirq.PauliMeasurementGate(
        cirq.DensePauliString(paulis, coefficient=coefficient), key=gate.mkey
    ).on(*untagged.qubits)
    controls = sorted(operation.classical_controls, key=repr)
    return translated.with_tags(*uncontrolled.tags).with_classical_controls(*controls)


def _conjugate_controlled_pauli(
    operation: cirq.Operation,
    frames: dict[cirq.Qid, cirq.SingleQubitCliffordGate],
) -> cirq.Operation | None:
    controls = sorted(operation.classical_controls, key=repr)
    if not controls:
        return None
    uncontrolled = operation.without_classical_controls()
    untagged = uncontrolled.untagged
    if (
        len(untagged.qubits) != 1
        or not isinstance(untagged.gate, cirq.Pauli)
        or untagged.qubits[0] not in frames
    ):
        return None

    qubit = untagged.qubits[0]
    conjugated, _ = _conjugate_pauli(untagged.gate, frames[qubit])
    return conjugated(qubit).with_tags(*uncontrolled.tags).with_classical_controls(*controls)


def _terminal_measurement_operations(
    operation: cirq.Operation,
    frames: dict[cirq.Qid, cirq.SingleQubitCliffordGate],
) -> list[cirq.Operation]:
    """Consume frames into basis rotations and a standard terminal measurement."""
    gate = operation.untagged.gate
    assert isinstance(gate, cirq.MeasurementGate)
    invert_mask = list(gate.full_invert_mask())
    basis_changes: list[cirq.Operation] = []

    for index, qubit in enumerate(operation.qubits):
        frame = frames.pop(qubit, None)
        if frame is None:
            continue
        pauli, flip = _conjugate_pauli(cirq.Z, frame)
        if pauli == cirq.X:
            basis_changes.append(cirq.H(qubit))
        elif pauli == cirq.Y:
            basis_changes.extend((cirq.S(qubit) ** -1, cirq.H(qubit)))
        if flip:
            invert_mask[index] = not invert_mask[index]

    translated_gate = cirq.MeasurementGate(
        num_qubits=len(operation.qubits),
        key=gate.mkey,
        invert_mask=tuple(invert_mask),
        confusion_map=gate.confusion_map,
    )
    translated = translated_gate.on(*operation.qubits).with_tags(*operation.tags)
    return [*basis_changes, translated]


def _measurement_keys(circuit: cirq.AbstractCircuit) -> tuple[set[str], set[str]]:
    ppm_keys: set[str] = set()
    head_keys: set[str] = set()
    for operation in circuit.all_operations():
        for tag in operation.tags:
            if isinstance(tag, PPMTag):
                ppm_keys.add(tag.measurement_key)
                head_keys.add(tag.head_measurement_key)
    return ppm_keys, head_keys


def propagate_single_qubit_cliffords(  # noqa: C901
    circuit: cirq.AbstractCircuit,
) -> cirq.Circuit:
    """Push untagged single-qubit Cliffords through a PPM-converted circuit.

    Clifford frames conjugate Pauli-product measurement observables and classically controlled
    Pauli corrections. A frame reaching a terminal computational-basis measurement is reduced to
    an X/Y/Z basis change while preserving the measurement key, record shape, tags, and inversion
    semantics. A frame on an unmeasured output is emitted as one canonical Clifford gate at the end
    of the circuit.

    Tagged operations are structural compiler primitives and are not collected as movable input
    Cliffords. Unsupported operations act as conservative barriers: frames on their qubits are
    materialized immediately before them.

    Args:
        circuit: Circuit produced by :func:`convert_cnot_groups_to_ppms`.

    Returns:
        A circuit with movable single-qubit Clifford gates propagated forward.
    """
    operations = list(circuit.all_operations())
    last_use = {
        qubit: index for index, operation in enumerate(operations) for qubit in operation.qubits
    }
    ppm_keys, head_keys = _measurement_keys(circuit)
    frames: dict[cirq.Qid, cirq.SingleQubitCliffordGate] = {}
    output: list[cirq.Operation] = []

    for index, operation in enumerate(operations):
        clifford = _as_movable_clifford(operation)
        if clifford is not None:
            qubit = operation.qubits[0]
            previous = frames.get(qubit, cirq.SingleQubitCliffordGate.I)
            combined = previous.merged_with(clifford)
            if combined == cirq.SingleQubitCliffordGate.I:
                frames.pop(qubit, None)
            else:
                frames[qubit] = combined
            continue

        gate = operation.without_classical_controls().untagged.gate
        if isinstance(gate, cirq.PauliMeasurementGate):
            output.append(_conjugate_pauli_measurement(operation, frames))
            key = str(gate.mkey)
            if key in head_keys:
                for qubit in operation.qubits:
                    frames.pop(qubit, None)
            elif key not in ppm_keys:
                for qubit in operation.qubits:
                    if last_use[qubit] == index:
                        frames.pop(qubit, None)
            continue

        if isinstance(gate, cirq.MeasurementGate):
            output.extend(_terminal_measurement_operations(operation, frames))
            continue

        translated_correction = _conjugate_controlled_pauli(operation, frames)
        if translated_correction is not None:
            output.append(translated_correction)
            continue

        if isinstance(gate, cirq.ResetChannel):
            for qubit in operation.qubits:
                frames.pop(qubit, None)
            output.append(operation)
            continue

        barriers = [qubit for qubit in operation.qubits if qubit in frames]
        output.extend(frames.pop(qubit)(qubit) for qubit in barriers)
        output.append(operation)

    output.extend(frame(qubit) for qubit, frame in sorted(frames.items()))
    return cirq.Circuit(output, strategy=cirq.InsertStrategy.NEW)
