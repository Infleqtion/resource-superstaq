"""Orchestrate logical PPM compilation; policies and mechanics live in separate modules."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cirq

from resource_estimation.compile_gateset.ppm_compiler.metadata import PPMTag
from resource_estimation.compile_gateset.ppm_compiler.ppm_frames import (
    _transitive_frame_corrections,
)
from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import (
    UnresolvableSchedulingConflictError,
    _extract_groups,
    _extract_terminal_measurements,
    _FreshNames,
)
from resource_estimation.compile_gateset.ppm_compiler.ppm_scheduling import _plan_schedule

if TYPE_CHECKING:
    from resource_estimation.compile_gateset.ppm_compiler.heuristics import PPMSchedulingPolicy
    from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import _Group, _SchedulePlan

__all__ = [
    "PPMTag",
    "UnresolvableSchedulingConflictError",
    "convert_cnot_groups_to_ppms",
]


def convert_cnot_groups_to_ppms(
    circuit: cirq.AbstractCircuit, *, policy: PPMSchedulingPolicy | None = None
) -> cirq.Circuit:
    """Replace tagged CNOT merge groups with executable PPM teleportation primitives.

    Input lifetimes must already be separated. Groups requiring additional wire splits
    or unsafe reordering remain CNOTs; compatible groups become PPMs. Terminal readouts
    are mapped to output wires. Physical allocation is a subsequent pass.

    Args:
        circuit: Normalized circuit produced by :func:`identify_cnot_merge_groups`.
        policy: Ready-node and conflicting-group rejection priorities. The default rejects
            smaller conflicting groups first. This greedy choice need not maximize savings.

    Returns:
        A mixed Clifford/measurement circuit with feed-forward Pauli corrections.

    Raises:
        ValueError: If merge metadata is inconsistent or a measured input qubit is reused without
            first being reset.
    """
    operations, terminal_measurements = _extract_terminal_measurements(circuit)
    if any(not cirq.has_stabilizer_effect(operation) for operation in operations):
        raise ValueError("PPM conversion requires a Clifford input circuit")
    groups = _extract_groups(operations, _FreshNames(circuit))
    if not groups:
        return circuit.unfreeze(copy=True)

    operations, groups, plan = _plan_schedule(operations, groups, policy=policy)
    output = _materialize_schedule(operations, groups, plan)
    output.append(
        (measurement.transform_qubits(plan.wires.outputs) for measurement in terminal_measurements),
        strategy=cirq.InsertStrategy.NEW,
    )
    return output


def _ppm_initialization_operation(group: _Group, ppm: cirq.Operation) -> cirq.Operation:
    head_input, _, *participants = ppm.qubits
    tag = PPMTag(
        group.group_id,
        group.basis,
        head_input,
        group.output,
        tuple(participants),
        cirq.measurement_key_name(ppm),
        group.head_key,
    )
    initialization = cirq.I(group.output) if group.basis is cirq.Z else cirq.H(group.output)
    return initialization.with_tags(tag)


def _ppm_finalize_operations(group: _Group, ppm: cirq.Operation) -> list[cirq.Operation]:
    head_input, head_output, *participants = ppm.qubits
    head_string: cirq.PauliString[cirq.Qid] = cirq.PauliString({head_input: group.basis})

    return [
        cirq.measure_single_paulistring(head_string, key=group.head_key),
        group.basis(head_output).with_classical_controls(cirq.measurement_key_name(ppm)),
        *(
            group.measurement_basis(q).with_classical_controls(group.head_key)
            for q in (head_output, *participants)
        ),
    ]


def _materialize_schedule(
    operations: list[cirq.Operation], groups: dict[int, _Group], plan: _SchedulePlan
) -> cirq.Circuit:
    ppms = {
        node.identifier: op for node, op in plan.operations.items() if node.kind == "ppm_measure"
    }
    return cirq.Circuit(
        [
            _ppm_initialization_operation(group, ppms[group.group_id])
            for group in sorted(groups.values(), key=lambda item: item.group_id)
        ],
        [
            plan.operations[node]
            if node.kind != "ppm_finalize"
            else _ppm_finalize_operations(groups[node.identifier], ppms[node.identifier])
            for node in plan.nodes
        ],
        _transitive_frame_corrections(operations, groups, plan),
        strategy=cirq.InsertStrategy.NEW,
    )
