"""Causal dependency construction and topological PPM scheduling."""

from __future__ import annotations

import heapq
from collections import defaultdict
from typing import TYPE_CHECKING

import cirq

from resource_estimation.compile_gateset.ppm_compiler.cnot_merging import CNOTMergeTag
from resource_estimation.compile_gateset.ppm_compiler.heuristics import PPMSchedulingPolicy
from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import (
    ScheduleNode,
    UnresolvableSchedulingConflictError,
    _merge_tag,
    _other_qubit,
    _resolve_ppms,
    _SchedulePlan,
    _WireMap,
)

if TYPE_CHECKING:
    from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import (
        _Group,
    )


def _add_edge(
    edges: defaultdict[ScheduleNode, set[ScheduleNode]],
    indegree: defaultdict[ScheduleNode, int],
    left: ScheduleNode,
    right: ScheduleNode,
) -> None:
    if left == right or right in edges[left]:
        return
    edges[left].add(right)
    indegree[right] += 1
    indegree[left] += 0


def _schedule_nodes(  # noqa: C901
    operations: list[cirq.Operation],
    groups: dict[int, _Group],
    wires: _WireMap,
    *,
    policy: PPMSchedulingPolicy,
) -> tuple[list[ScheduleNode], dict[ScheduleNode, cirq.Operation]]:
    ppms = _resolve_ppms(groups, wires)
    observables = {}
    for group_id, ppm in ppms.items():
        assert isinstance(ppm.gate, cirq.PauliMeasurementGate)
        observables[group_id] = ppm.gate.observable().on(*ppm.qubits)
    group_nodes = {
        group_id: ScheduleNode("ppm_measure", group_id, 2 * group.members[0][0])
        for group_id, group in groups.items()
    }
    group_finalize_nodes = {
        group_id: ScheduleNode("ppm_finalize", group_id, 2 * group.members[-1][0] + 1)
        for group_id, group in groups.items()
    }
    operation_nodes: dict[ScheduleNode, cirq.Operation] = {
        group_nodes[group_id]: ppm for group_id, ppm in ppms.items()
    }
    segment_events: defaultdict[cirq.Qid, list[tuple[int, ScheduleNode]]] = defaultdict(list)

    for index, operation in enumerate(operations):
        mapped_qubits = tuple(wires.physical_qubit(q, index) for q in operation.qubits)
        tag = _merge_tag(operation)
        if tag is not None:
            node = group_nodes[tag.group_id]
        else:
            node = ScheduleNode("operation", index, 2 * index)
            operation_nodes[node] = operation.with_qubits(*mapped_qubits)
        for qubit in mapped_qubits:
            segment_events[qubit].append((2 * index, node))

    for group_id, group in groups.items():
        segment_events[group.output].append(
            (group_finalize_nodes[group_id].position, group_nodes[group_id])
        )

    edges: defaultdict[ScheduleNode, set[ScheduleNode]] = defaultdict(set)
    indegree: defaultdict[ScheduleNode, int] = defaultdict(int)

    for events in segment_events.values():
        ordered = [node for _, node in sorted(events, key=lambda item: (item[0], item[1].kind))]
        previous_operation = None
        pending_ppms: set[ScheduleNode] = set()
        for node in ordered:
            if previous_operation is not None:
                _add_edge(edges, indegree, previous_operation, node)
            if node.kind == "ppm_measure":
                for pending in pending_ppms:
                    if pending != node and not cirq.commutes(
                        observables[pending.identifier], observables[node.identifier]
                    ):
                        _add_edge(edges, indegree, group_finalize_nodes[pending.identifier], node)
                pending_ppms.add(node)
            else:
                for pending in pending_ppms:
                    _add_edge(edges, indegree, group_finalize_nodes[pending.identifier], node)
                pending_ppms.clear()
                previous_operation = node

    for group_id, node in group_nodes.items():
        _add_edge(edges, indegree, node, group_finalize_nodes[group_id])
        # Commuting events can break transitive ordering along a wire. Every PPM
        # using a head input must precede its destructive readout, not just its neighbor.
        for _, event in segment_events[ppms[group_id].qubits[0]]:
            if event.kind == "ppm_measure":
                _add_edge(edges, indegree, event, group_finalize_nodes[group_id])
        for _, event in segment_events[groups[group_id].output]:
            if event.kind == "operation":
                _add_edge(edges, indegree, group_finalize_nodes[group_id], event)

    all_nodes = set(operation_nodes) | set(group_finalize_nodes.values())
    for node in all_nodes:
        indegree[node] += 0

    # Dependencies above are semantic constraints. The policy only prioritizes ready nodes.
    ready = [
        (policy.ready_priority(node), node.position, node.kind, node.identifier, node)
        for node in all_nodes
        if not indegree[node]
    ]
    heapq.heapify(ready)
    schedule: list[ScheduleNode] = []
    while ready:
        *_, node = heapq.heappop(ready)
        schedule.append(node)
        for successor in edges[node]:
            indegree[successor] -= 1
            if not indegree[successor]:
                heapq.heappush(
                    ready,
                    (
                        policy.ready_priority(successor),
                        successor.position,
                        successor.kind,
                        successor.identifier,
                        successor,
                    ),
                )

    if len(schedule) != len(all_nodes):
        cyclic_nodes = tuple(node for node in all_nodes if indegree[node])
        conflicting = sorted(f"{node.kind}:{node.identifier}" for node in cyclic_nodes)
        raise UnresolvableSchedulingConflictError(
            "Unable to align PPM groups without violating a non-commuting operation order; "
            f"cyclic nodes: {', '.join(conflicting)}",
            cyclic_nodes,
        )
    return schedule, operation_nodes


def _conflicting_groups(groups: dict[int, _Group], wires: _WireMap) -> set[int]:
    """Find structural conflicts before attempting temporal alignment.

    For example, repeated physical operands cannot form one PPM. 
    """
    groups_on_wire: defaultdict[cirq.Qid, set[int]] = defaultdict(set)
    for group in groups.values():
        inputs = {wires.physical_qubit(group.head, i) for i, _ in group.members}
        if len(inputs) != 1:
            raise ValueError(f"Merge group {group.group_id} crosses a split in its head wire")
        participants = [wires.physical_qubit(_other_qubit(group, op), i) for i, op in group.members]
        if len(set(participants)) != len(participants):
            return {group.group_id}
        shared_counts: defaultdict[int, int] = defaultdict(int)
        logical_wires = {group.head, *(_other_qubit(group, op) for _, op in group.members)}
        for qubit in sorted(logical_wires):
            for other in sorted(groups_on_wire[qubit]):
                shared_counts[other] += 1
                if shared_counts[other] > 1:
                    return {other, group.group_id}
            groups_on_wire[qubit].add(group.group_id)
    return set()


def _plan_schedule(
    operations: list[cirq.Operation],
    groups: dict[int, _Group],
    *,
    policy: PPMSchedulingPolicy | None = None,
) -> tuple[list[cirq.Operation], dict[int, _Group], _SchedulePlan]:
    """Reject conflicting groups until a schedule exists.

    The choice of rejected group is heuristic. Every retry rebuilds physical
    operands and dependencies because removing a head split can introduce conflicts.
    Rejected CNOTs remain ordinary operations and constrain subsequent scheduling.
    """
    policy = PPMSchedulingPolicy() if policy is None else policy
    selected = groups.copy()
    while True:
        retained = [
            op.untagged.with_tags(*(t for t in op.tags if not isinstance(t, CNOTMergeTag)))
            if (tag := _merge_tag(op)) is not None and tag.group_id not in selected
            else op
            for op in operations
        ]
        wires = _WireMap(selected)
        conflicts = _conflicting_groups(selected, wires)
        if not conflicts:
            try:
                nodes, payloads = _schedule_nodes(retained, selected, wires, policy=policy)
            except UnresolvableSchedulingConflictError as error:
                conflicts = {
                    node.identifier
                    for node in error.cyclic_nodes
                    if node.kind in ("ppm_measure", "ppm_finalize")
                }
                if not conflicts:
                    raise
            else:
                return retained, selected, _SchedulePlan(wires, nodes, payloads)
        rejected = min(
            conflicts,
            key=lambda group_id: (
                policy.fallback_priority(group_id, len(selected[group_id].members)),
                group_id,
            ),
        )
        del selected[rejected]
