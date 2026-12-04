"""Causal dependency construction and topological PPM scheduling."""

from __future__ import annotations

import dataclasses
import heapq
from collections import defaultdict
from typing import TYPE_CHECKING, cast

import cirq
import networkx as nx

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

_PPM_KINDS = ("ppm_measure", "ppm_finalize")


@dataclasses.dataclass
class _Events:
    """Nodes of one scheduling attempt and the wire segments they act on."""

    measure: dict[int, ScheduleNode]
    finalize: dict[int, ScheduleNode]
    payloads: dict[ScheduleNode, cirq.Operation]
    on_wire: defaultdict[cirq.Qid, list[tuple[int, ScheduleNode]]]
    observables: dict[int, cirq.PauliString[cirq.Qid]]
    heads: dict[int, cirq.Qid]


def _add_edge(
    edges: defaultdict[ScheduleNode, set[ScheduleNode]],
    indegree: defaultdict[ScheduleNode, int],
    left: ScheduleNode,
    right: ScheduleNode,
) -> None:
    """Repeated edges and self-loops are ignored."""
    if left == right or right in edges[left]:
        return
    edges[left].add(right)
    indegree[right] += 1
    indegree[left] += 0


@dataclasses.dataclass
class _Graph:
    """Dependency edges and unmet-dependency counts."""

    edges: defaultdict[ScheduleNode, set[ScheduleNode]] = dataclasses.field(
        default_factory=lambda: defaultdict(set)
    )
    indegree: defaultdict[ScheduleNode, int] = dataclasses.field(
        default_factory=lambda: defaultdict(int)
    )

    def connect(self, left: ScheduleNode, right: ScheduleNode) -> None:
        _add_edge(self.edges, self.indegree, left, right)


def _sort_key(node: ScheduleNode) -> tuple[int, str, int]:
    return node.position, node.kind, node.identifier


def _ppm_observables(
    ppms: dict[int, cirq.Operation],
) -> dict[int, cirq.PauliString[cirq.Qid]]:
    """Map each group ID to the Pauli observable its PPM measures."""
    return {
        group_id: cast(cirq.PauliMeasurementGate, ppm.gate).observable().on(*ppm.qubits)
        for group_id, ppm in ppms.items()
    }


def _build_events(
    operations: list[cirq.Operation], groups: dict[int, _Group], wires: _WireMap
) -> _Events:
    """Create a measure node and a finalize node per group, plus one node per remaining operation."""
    ppms = _resolve_ppms(groups, wires)
    # Measure sits at the group's first member; finalize just after its last member.
    measure = {i: ScheduleNode("ppm_measure", i, 2 * g.members[0][0]) for i, g in groups.items()}
    finalize = {
        i: ScheduleNode("ppm_finalize", i, 2 * g.members[-1][0] + 1) for i, g in groups.items()
    }
    payloads = {measure[i]: ppm for i, ppm in ppms.items()}
    heads = {i: ppm.qubits[0] for i, ppm in ppms.items()}
    observables = _ppm_observables(ppms)
    events = _Events(measure, finalize, payloads, defaultdict(list), observables, heads)
    _place_operations(events, operations, wires)
    for group_id, group in groups.items():
        events.on_wire[group.output].append((finalize[group_id].position, measure[group_id]))
    return events


def _place_operations(events: _Events, operations: list[cirq.Operation], wires: _WireMap) -> None:
    """Record which node acts on each physical wire, in source order."""
    for index, operation in enumerate(operations):
        mapped = tuple(wires.physical_qubit(q, index) for q in operation.qubits)
        tag = _merge_tag(operation)
        if tag is not None:
            node = events.measure[tag.group_id]
        else:
            node = ScheduleNode("operation", index, 2 * index)
            events.payloads[node] = operation.with_qubits(*mapped)
        for qubit in mapped:
            events.on_wire[qubit].append((2 * index, node))


def _add_wire_edges(graph: _Graph, events: _Events) -> None:
    """Order events along each wire. Commuting PPMs on a wire may be reordered."""
    for wire_events in events.on_wire.values():
        ordered = [n for _, n in sorted(wire_events, key=lambda item: (item[0], item[1].kind))]
        previous_operation = None
        pending: list[ScheduleNode] = []
        for node in ordered:
            if previous_operation is not None:
                graph.connect(previous_operation, node)
            if node.kind == "ppm_measure":
                _order_after_conflicting(graph, events, pending, node)
                pending.append(node)
            else:
                for earlier in pending:
                    graph.connect(events.finalize[earlier.identifier], node)
                pending.clear()
                previous_operation = node


def _order_after_conflicting(
    graph: _Graph, events: _Events, pending: list[ScheduleNode], node: ScheduleNode
) -> None:
    """Finalize each earlier PPM that does not commute with ``node`` before ``node`` starts."""
    observable = events.observables[node.identifier]
    for earlier in pending:
        if not cirq.commutes(events.observables[earlier.identifier], observable):
            graph.connect(events.finalize[earlier.identifier], node)


def _add_group_edges(graph: _Graph, groups: dict[int, _Group], events: _Events) -> None:
    """Add the edges that tie each group's measure, finalize, head and output together."""
    for group_id, group in groups.items():
        finalize = events.finalize[group_id]
        graph.connect(events.measure[group_id], finalize)
        # Commuting events can break transitive ordering along a wire. Every PPM
        # using a head input must precede its destructive readout, not just its neighbor.
        for _, event in events.on_wire[events.heads[group_id]]:
            if event.kind == "ppm_measure":
                graph.connect(event, finalize)
        for _, event in events.on_wire[group.output]:
            if event.kind == "operation":
                graph.connect(finalize, event)


def _cyclic_nodes(graph: _Graph) -> tuple[ScheduleNode, ...]:
    """Nodes on a cycle, not merely downstream of one."""
    digraph = nx.DiGraph((left, right) for left, rights in graph.edges.items() for right in rights)
    components = (c for c in nx.strongly_connected_components(digraph) if len(c) > 1)
    return tuple(sorted((n for c in components for n in c), key=_sort_key))


def _push_ready(
    ready: list[tuple[object, ...]], policy: PPMSchedulingPolicy, node: ScheduleNode
) -> None:
    """Queue a ready node. The trailing fields make ties deterministic."""
    heapq.heappush(ready, (policy.ready_priority(node), *_sort_key(node), node))


def _order_nodes(
    graph: _Graph, all_nodes: set[ScheduleNode], policy: PPMSchedulingPolicy
) -> list[ScheduleNode]:
    """Topologically sort, taking the policy's most preferred ready node first."""
    indegree = {node: graph.indegree[node] for node in all_nodes}
    ready: list[tuple[object, ...]] = []
    for node in (n for n in all_nodes if not indegree[n]):
        _push_ready(ready, policy, node)
    schedule: list[ScheduleNode] = []
    while ready:
        node = cast(ScheduleNode, heapq.heappop(ready)[-1])
        schedule.append(node)
        for successor in graph.edges[node]:
            indegree[successor] -= 1
            if not indegree[successor]:
                _push_ready(ready, policy, successor)
    if len(schedule) != len(all_nodes):
        raise _cycle_error(graph)
    return schedule


def _cycle_error(graph: _Graph) -> UnresolvableSchedulingConflictError:
    cyclic = _cyclic_nodes(graph)
    names = ", ".join(f"{node.kind}:{node.identifier}" for node in cyclic)
    return UnresolvableSchedulingConflictError(
        "Unable to align PPM groups without violating a non-commuting operation order; "
        f"cyclic nodes: {names}",
        cyclic,
    )


def _schedule_nodes(
    operations: list[cirq.Operation],
    groups: dict[int, _Group],
    wires: _WireMap,
    *,
    policy: PPMSchedulingPolicy,
) -> tuple[list[ScheduleNode], dict[ScheduleNode, cirq.Operation]]:
    """Build the dependency graph, then order it."""
    events = _build_events(operations, groups, wires)
    graph = _Graph()
    all_nodes = set(events.payloads) | set(events.finalize.values())
    _add_wire_edges(graph, events)
    _add_group_edges(graph, groups, events)
    # Dependencies above are semantic constraints. The policy only prioritizes ready nodes.
    return _order_nodes(graph, all_nodes, policy), events.payloads


def _check_head_is_unsplit(group: _Group, wires: _WireMap) -> None:
    """Raise if the group's head input lands on more than one physical wire."""
    inputs = {wires.physical_qubit(group.head, i) for i, _ in group.members}
    if len(inputs) != 1:
        raise ValueError(f"Merge group {group.group_id} crosses a split in its head wire")


def _has_repeated_operand(group: _Group, wires: _WireMap) -> bool:
    """Whether two members land on the same physical qubit."""
    participants = [wires.physical_qubit(_other_qubit(group, op), i) for i, op in group.members]
    return len(set(participants)) != len(participants)


def _find_double_overlap(group: _Group, groups_on_wire: dict[cirq.Qid, set[int]]) -> int | None:
    """Return an earlier group that shares two or more logical wires with ``group``."""
    shared_counts: defaultdict[int, int] = defaultdict(int)
    logical_wires = {group.head, *(_other_qubit(group, op) for _, op in group.members)}
    for qubit in sorted(logical_wires):
        for other in sorted(groups_on_wire[qubit]):
            shared_counts[other] += 1
            if shared_counts[other] > 1:
                return other
        groups_on_wire[qubit].add(group.group_id)
    return None


def _conflicting_groups(groups: dict[int, _Group], wires: _WireMap) -> set[int]:
    """Find structural conflicts before attempting temporal alignment.

    For example, repeated physical operands cannot form one PPM.
    """
    groups_on_wire: defaultdict[cirq.Qid, set[int]] = defaultdict(set)
    for group in groups.values():
        _check_head_is_unsplit(group, wires)
        if _has_repeated_operand(group, wires):
            return {group.group_id}
        other = _find_double_overlap(group, groups_on_wire)
        if other is not None:
            return {other, group.group_id}
    return set()


def _strip_merge_tag(operation: cirq.Operation) -> cirq.Operation:
    kept = (tag for tag in operation.tags if not isinstance(tag, CNOTMergeTag))
    return operation.untagged.with_tags(*kept)


def _retain_operations(
    operations: list[cirq.Operation], selected: dict[int, _Group]
) -> list[cirq.Operation]:
    return [
        _strip_merge_tag(op)
        if (tag := _merge_tag(op)) is not None and tag.group_id not in selected
        else op
        for op in operations
    ]


def _try_schedule(
    retained: list[cirq.Operation],
    selected: dict[int, _Group],
    wires: _WireMap,
    policy: PPMSchedulingPolicy,
) -> _SchedulePlan | set[int]:
    """Return a plan, or the IDs of the groups on a scheduling cycle."""
    try:
        nodes, payloads = _schedule_nodes(retained, selected, wires, policy=policy)
    except UnresolvableSchedulingConflictError as error:
        cyclic_groups = {n.identifier for n in error.cyclic_nodes if n.kind in _PPM_KINDS}
        if not cyclic_groups:
            raise  # The cycle has no PPM in it, so rejecting a group cannot help.
        return cyclic_groups
    return _SchedulePlan(wires, nodes, payloads)


def _pick_rejection(
    conflicts: set[int], selected: dict[int, _Group], policy: PPMSchedulingPolicy
) -> int:
    """Choose the conflicting group the policy most prefers to reject."""
    return min(
        conflicts,
        key=lambda group_id: (
            policy.fallback_priority(group_id, len(selected[group_id].members)),
            group_id,
        ),
    )


def _attempt_schedule(
    operations: list[cirq.Operation], selected: dict[int, _Group], policy: PPMSchedulingPolicy
) -> tuple[list[cirq.Operation], _SchedulePlan | set[int]]:
    """Try to schedule the selected groups; on failure return the groups in conflict."""
    retained = _retain_operations(operations, selected)
    wires = _WireMap(selected)
    conflicts = _conflicting_groups(selected, wires)
    return retained, conflicts or _try_schedule(retained, selected, wires, policy)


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
        retained, result = _attempt_schedule(operations, selected, policy)
        if isinstance(result, _SchedulePlan):
            return retained, selected, result
        del selected[_pick_rejection(result, selected, policy)]
