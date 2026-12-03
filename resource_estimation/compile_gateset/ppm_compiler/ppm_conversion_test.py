from __future__ import annotations

from collections import defaultdict

import cirq

from resource_estimation.compile_gateset.ppm_compiler import CNOTMergeTag, ppm_ir, ppm_scheduling


def test_wire_map_matches_source_lifetimes_and_is_a_snapshot() -> None:
    q0, q1, untouched = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(
        cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z)),
        cirq.CNOT(q1, untouched).with_tags(CNOTMergeTag(1, cirq.Z)),
        cirq.H(q0),
        cirq.CNOT(q0, untouched).with_tags(CNOTMergeTag(2, cirq.Z)),
        strategy=cirq.InsertStrategy.NEW,
    )
    groups = ppm_ir._extract_groups(list(circuit.all_operations()), ppm_ir._FreshNames(circuit))
    groups = {group_id: groups[group_id] for group_id in (2, 0, 1)}
    wires = ppm_ir._WireMap(groups)
    for logical in (q0, q1, untouched):
        for index in range(6):
            expected: cirq.Qid = logical
            for group in sorted(groups.values(), key=lambda group: group.members[-1][0]):
                if group.head == logical and group.members[-1][0] < index:
                    expected = group.output
            assert wires.physical_qubit(logical, index) == expected
    assert wires.outputs == {q0: groups[2].output, q1: groups[1].output}
    previous = wires.outputs.copy()
    del groups[2]
    assert wires.outputs == previous
    assert wires.physical_qubit(q0, 10) == previous[q0]
    assert ppm_ir._WireMap(groups).physical_qubit(q0, 10) == groups[0].output


def test_fresh_names_skip_collisions() -> None:
    q0 = cirq.NamedQubit("PPM_0_Z_head")
    names = ppm_ir._FreshNames(cirq.Circuit(cirq.measure(q0, key="ppm_0")))

    assert names.qubit("PPM_0_Z_head") == cirq.NamedQubit("PPM_0_Z_head_1")
    assert names.key("ppm_0") == "ppm_0_1"


def test_duplicate_scheduler_edges_are_ignored() -> None:
    left = ppm_ir.ScheduleNode("test", 0, 0)
    right = ppm_ir.ScheduleNode("test", 1, 1)
    edges: defaultdict[ppm_ir.ScheduleNode, set[ppm_ir.ScheduleNode]] = defaultdict(set)
    indegree: defaultdict[ppm_ir.ScheduleNode, int] = defaultdict(int)

    ppm_scheduling._add_edge(edges, indegree, left, right)
    ppm_scheduling._add_edge(edges, indegree, left, right)

    assert indegree[right] == 1
