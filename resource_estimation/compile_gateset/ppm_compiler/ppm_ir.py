"""Source attachments, wire splits and unscheduled native Cirq measurements."""

from __future__ import annotations

import dataclasses
from bisect import bisect_left
from collections import defaultdict

import cirq

from resource_estimation.compile_gateset.ppm_compiler.cnot_merging import CNOTMergeTag, _cnot_qubits


class UnresolvableSchedulingConflictError(ValueError):
    """Raised when tagged groups cannot be contracted into a causal PPM schedule."""

    def __init__(self, message: str, cyclic_nodes: tuple[ScheduleNode, ...] = ()) -> None:
        super().__init__(message)
        self.cyclic_nodes = cyclic_nodes


@dataclasses.dataclass(frozen=True)
class _Group:
    """Source CNOT attachments and teleportation metadata, independent of a schedule."""

    group_id: int
    basis: cirq.Pauli
    members: tuple[tuple[int, cirq.Operation], ...]
    head: cirq.Qid
    output: cirq.Qid
    ppm_key: str
    head_key: str

    @property
    def measurement_basis(self) -> cirq.Pauli:
        return cirq.X if self.basis is cirq.Z else cirq.Z


@dataclasses.dataclass(frozen=True)
class ScheduleNode:
    """Immutable scheduling event exposed to ranking policies.

    ``kind`` is operation, ppm_measure or ppm_finalize.
    ``position`` uses doubled source-operation indices, with intervening events at odd values.
    ``identifier`` is the operation index or merge-group ID for that kind.
    """

    kind: str
    identifier: int
    position: int


@dataclasses.dataclass
class _SchedulePlan:
    """Resolved wires and event order with native Cirq operation payloads."""

    wires: _WireMap
    nodes: list[ScheduleNode]
    operations: dict[ScheduleNode, cirq.Operation]


class _FreshNames:
    def __init__(self, circuit: cirq.AbstractCircuit) -> None:
        self.used_qubits = set(circuit.all_qubits())
        self.used_keys = set(cirq.measurement_key_names(circuit))

    def qubit(self, base: str) -> cirq.NamedQubit:
        suffix = 0
        while True:
            name = base if suffix == 0 else f"{base}_{suffix}"
            qubit = cirq.NamedQubit(name)
            if qubit not in self.used_qubits:
                self.used_qubits.add(qubit)
                return qubit
            suffix += 1

    def key(self, base: str) -> str:
        suffix = 0
        while True:
            key = base if suffix == 0 else f"{base}_{suffix}"
            if key not in self.used_keys:
                self.used_keys.add(key)
                return key
            suffix += 1


def _extract_terminal_measurements(
    circuit: cirq.AbstractCircuit,
) -> tuple[list[cirq.Operation], list[cirq.Operation]]:
    """Separate terminal readouts from a circuit with already-normalized lifetimes."""
    operations: list[cirq.Operation] = []
    terminal_measurements: list[cirq.Operation] = []
    measured_qubits: set[cirq.Qid] = set()
    for operation in circuit.all_operations():
        reused = measured_qubits.intersection(operation.qubits)
        if reused:
            raise ValueError(
                "Input measurements must terminate each measured qubit's lifetime; "
                f"later operation uses: {sorted(reused)}. "
                "Run separate_qubit_lifetimes before resource injection and CNOT grouping."
            )
        if cirq.is_measurement(operation):
            measured_qubits.update(operation.qubits)
            terminal_measurements.append(operation)
        else:
            operations.append(operation)
    return operations, terminal_measurements


def _merge_tag(operation: cirq.Operation) -> CNOTMergeTag | None:
    tags = [tag for tag in operation.tags if isinstance(tag, CNOTMergeTag)]
    if len(tags) > 1:
        raise ValueError(f"CNOT has multiple merge tags: {operation!r}")
    return tags[0] if tags else None


class _WireMap:
    """Snapshot of head-wire replacements, derived from the selected CNOT groups."""

    def __init__(self, groups: dict[int, _Group]) -> None:
        by_head: defaultdict[cirq.Qid, list[_Group]] = defaultdict(list)
        for group in groups.values():
            by_head[group.head].append(group)
        self.wires = {}
        for head, head_groups in by_head.items():
            ordered = sorted(head_groups, key=lambda group: group.members[-1][0])
            self.wires[head] = (
                [group.members[-1][0] for group in ordered],
                [group.output for group in ordered],
            )
        self.outputs = {head: outputs[-1] for head, (_, outputs) in self.wires.items()}

    def physical_qubit(self, logical_qubit: cirq.Qid, operation_index: int) -> cirq.Qid:
        """Use a group's output only after its last source CNOT."""
        ends, outputs = self.wires.get(logical_qubit, ([], []))
        index = bisect_left(ends, operation_index) - 1
        return outputs[index] if index >= 0 else logical_qubit


def _extract_groups(operations: list[cirq.Operation], names: _FreshNames) -> dict[int, _Group]:
    tagged_members: defaultdict[int, list[tuple[int, cirq.Operation, CNOTMergeTag]]] = defaultdict(
        list
    )
    for index, operation in enumerate(operations):
        tag = _merge_tag(operation)
        if tag is None:
            continue
        if _cnot_qubits(operation) is None:
            raise ValueError(f"CNOTMergeTag must be attached to a CNOT: {operation!r}")
        tagged_members[tag.group_id].append((index, operation, tag))

    groups: dict[int, _Group] = {}
    for group_id, tagged_group in sorted(tagged_members.items()):
        bases = {tag.basis for _, _, tag in tagged_group}
        if len(bases) != 1:
            raise ValueError(f"Merge group {group_id} contains multiple spider bases")
        basis = bases.pop()
        heads = {operation.qubits[0 if basis is cirq.Z else 1] for _, operation, _ in tagged_group}
        if len(heads) != 1:
            raise ValueError(f"Merge group {group_id} does not have one shared head qubit")
        head = heads.pop()
        groups[group_id] = _Group(
            group_id=group_id,
            basis=basis,
            members=tuple((index, operation) for index, operation, _ in tagged_group),
            head=head,
            output=names.qubit(f"PPM_{group_id}_{basis}_head"),
            ppm_key=names.key(f"ppm_{group_id}"),
            head_key=names.key(f"ppm_{group_id}_head"),
        )
    return groups


def _other_qubit(group: _Group, operation: cirq.Operation) -> cirq.Qid:
    return operation.qubits[1 if group.basis is cirq.Z else 0]


def _resolve_ppms(groups: dict[int, _Group], wires: _WireMap) -> dict[int, cirq.Operation]:
    """Resolve attachments into unscheduled Pauli measurements for one set of wire splits.

    Operand order is head input, head output, then source-ordered participants. Repeated
    wire visits must already be split; they cannot be collapsed into one Pauli factor.
    The operations belong to this trial, not to the immutable source groups.
    """
    measurements = {}
    for group in groups.values():
        head_inputs = {wires.physical_qubit(group.head, index) for index, _ in group.members}
        if len(head_inputs) != 1:
            raise ValueError(f"Merge group {group.group_id} crosses a split in its head wire")
        participants = tuple(
            wires.physical_qubit(_other_qubit(group, operation), index)
            for index, operation in group.members
        )
        qubits = (head_inputs.pop(), group.output, *participants)
        if len(set(qubits)) != len(qubits):
            raise ValueError(
                f"Wire splits did not resolve repeated operands in group {group.group_id}"
            )
        measurements[group.group_id] = cirq.PauliMeasurementGate(
            [group.measurement_basis] * len(qubits), key=group.ppm_key
        ).on(*qubits)

    return measurements
