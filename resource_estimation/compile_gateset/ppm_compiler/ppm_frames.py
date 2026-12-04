"""Symbolic Pauli-frame propagation, modulo global phase"""

from __future__ import annotations

from typing import TYPE_CHECKING

import cirq

from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import (
    _merge_tag,
    _other_qubit,
)

if TYPE_CHECKING:
    from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import (
        _Group,
        _SchedulePlan,
    )


def _propagate_pauli_to_outputs(
    frame: cirq.PauliString[cirq.Qid],
    operations: list[cirq.Operation],
    start_index: int,
    output_mapping: dict[cirq.Qid, cirq.Qid],
) -> cirq.PauliString[cirq.Qid]:
    """Propagate one missing frame through the remaining logical Clifford circuit."""
    propagated = frame
    for operation in operations[start_index + 1 :]:
        if not set(propagated.qubits).intersection(operation.qubits):
            continue
        untagged = operation.untagged
        if isinstance(untagged.gate, cirq.ResetChannel):
            propagated = cirq.PauliString(
                {
                    qubit: pauli
                    for qubit, pauli in propagated.items()
                    if qubit not in operation.qubits
                }
            )
            continue
        propagated = propagated.after([untagged]).with_coefficient(1)

    return propagated.transform_qubits(output_mapping).with_coefficient(1)


def _transitive_frame_corrections(  # noqa: C901
    operations: list[cirq.Operation],
    groups: dict[int, _Group],
    plan: _SchedulePlan,
) -> list[cirq.Operation]:
    """Derive corrections caused by PPMs being scheduled before incoming Pauli frames.

    A later PPM can be scheduled before an incoming Pauli correction. Propagate the
    missing component through the source Clifford circuit to the logical outputs.
    """
    positions = {(node.kind, node.identifier): index for index, node in enumerate(plan.nodes)}
    output_mapping = plan.wires.outputs
    corrections: dict[str, cirq.PauliString[cirq.Qid]] = {}

    def add_missing(key: str, frame: cirq.PauliString[cirq.Qid], index: int) -> None:
        if not frame:
            return
        propagated = _propagate_pauli_to_outputs(frame, operations, index, output_mapping)
        corrections[key] = (corrections.get(key, cirq.PauliString()) * propagated).with_coefficient(
            1
        )

    def trace_source(  # noqa: C901
        key: str,
        qubit: cirq.Qid,
        pauli: cirq.Pauli,
        start_index: int,
        source_finalize_position: int,
    ) -> None:
        active_pauli = pauli
        for index in range(start_index + 1, len(operations)):
            operation = operations[index]
            if qubit not in operation.qubits:
                continue
            tag = _merge_tag(operation)
            untagged = operation.untagged
            if isinstance(untagged.gate, cirq.ResetChannel):
                return
            before: cirq.PauliString[cirq.Qid] = cirq.PauliString({qubit: active_pauli})
            after = before.after([untagged]).with_coefficient(1)
            if tag is None:
                conjugated = after.get(qubit)
                if len(operation.qubits) == 1 and not isinstance(conjugated, cirq.Pauli):
                    return
                if positions[("operation", index)] < source_finalize_position:
                    add_missing(key, (before * after).with_coefficient(1), index)
                elif isinstance(conjugated, cirq.Pauli):
                    active_pauli = conjugated
                continue

            target = groups[tag.group_id]
            target_measure_position = positions[("ppm_measure", target.group_id)]
            target_finalize_position = positions[("ppm_finalize", target.group_id)]

            if qubit == target.head:
                if target_finalize_position < source_finalize_position:
                    add_missing(key, after, index)
                elif target_measure_position < source_finalize_position:
                    # The product measurement has already happened, but the head measurement
                    # has not.  The latter still transfers the component opposite the group
                    # basis (including its CNOT fanout).  Only the group-basis component that
                    # should have flipped the earlier product measurement is missing.
                    if active_pauli != target.measurement_basis:
                        add_missing(
                            key,
                            cirq.PauliString({target.head: target.basis}),
                            index,
                        )
                # A PPM consumes its head.  If it was scheduled later, its own measurement
                # signals absorb this source; if it was earlier, the required output is already
                # represented by ``add_missing`` above.
                return

            if target_measure_position < source_finalize_position:
                add_missing(key, (before * after).with_coefficient(1), index)
            # Participant wires survive the PPM, so their original frame keeps moving.  Copied
            # components have already become an independently propagated missing frame.

    for group in groups.values():
        finalize_position = positions[("ppm_finalize", group.group_id)]
        last_member_index = group.members[-1][0]
        trace_source(
            group.ppm_key,
            group.head,
            group.basis,
            last_member_index,
            finalize_position,
        )
        trace_source(
            group.head_key,
            group.head,
            group.measurement_basis,
            last_member_index,
            finalize_position,
        )
        for index, operation in group.members:
            participant = _other_qubit(group, operation)
            trace_source(
                group.head_key,
                participant,
                group.measurement_basis,
                index,
                finalize_position,
            )

    return [
        pauli(qubit).with_classical_controls(key)
        for key, frame in sorted(corrections.items())
        for qubit, pauli in sorted(frame.items(), key=lambda item: str(item[0]))
    ]
