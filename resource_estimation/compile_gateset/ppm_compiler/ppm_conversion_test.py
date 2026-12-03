from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING

import cirq
import numpy as np
import pytest

from resource_estimation.compile_gateset.ppm_compiler import (
    CNOTMergeTag,
    PPMSchedulingPolicy,
    PPMTag,
    convert_cnot_groups_to_ppms,
    identify_cnot_merge_groups,
    ppm_ir,
    ppm_scheduling,
    separate_qubit_lifetimes,
)

if TYPE_CHECKING:
    from resource_estimation.compile_gateset.ppm_compiler import (
        ScheduleNode,
    )
    from resource_estimation.compile_gateset.ppm_compiler.heuristics import Priority


class _AlternateSchedule(PPMSchedulingPolicy):
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.calls: set[str] = set()

    def __bool__(self) -> bool:
        return False  # A supplied policy must not be replaced merely because it is falsey.

    def ready_priority(self, node: ScheduleNode) -> Priority:
        self.calls.add("ready")
        return (-node.position,) if self.mode == "latest" else (0,)

    def fallback_priority(self, group_id: int, member_count: int) -> Priority:
        self.calls.add("fallback")
        return (-group_id,)


@pytest.mark.parametrize("mode", ["latest", "tied"])
@pytest.mark.parametrize(
    "pairs",
    [
        [(0, 1), (1, 2)],
        [(0, 1), (1, 2), (0, 1)],
        [(1, 3), (2, 0), (1, 2), (3, 0)],
        [(3, 1), (3, 1), (0, 3), (2, 0), (0, 1), (1, 0), (0, 2)],
    ],
)
def test_alternate_scheduling_policies_preserve_channel(
    pairs: list[tuple[int, int]], mode: str
) -> None:
    q = cirq.LineQubit.range(4)
    original = cirq.Circuit(
        (cirq.CNOT(q[a], q[b]) for a, b in pairs), strategy=cirq.InsertStrategy.NEW
    )
    policy = _AlternateSchedule(mode)
    grouped = identify_cnot_merge_groups(original)
    transformed = convert_cnot_groups_to_ppms(grouped, policy=policy)
    assert "ready" in policy.calls
    if pairs == [(1, 3), (2, 0), (1, 2), (3, 0)]:
        assert "fallback" in policy.calls
    successors = {}
    for op in transformed.all_operations():
        for tag in op.tags:
            if isinstance(tag, PPMTag):
                successors[tag.head_input] = tag.head_output
    outputs = {}
    for logical in original.all_qubits():
        output = logical
        while output in successors:
            output = successors[output]
        outputs[logical] = output
    _assert_measurement_based_equivalence(original, transformed, outputs)
    assert transformed == convert_cnot_groups_to_ppms(grouped, policy=_AlternateSchedule(mode))


def test_explicit_default_scheduling_policy_matches_implicit_default() -> None:
    q = cirq.LineQubit.range(3)
    grouped = identify_cnot_merge_groups(cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.CNOT(q[1], q[2])))
    assert convert_cnot_groups_to_ppms(grouped) == convert_cnot_groups_to_ppms(
        grouped, policy=PPMSchedulingPolicy()
    )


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


def _embed_initial_state(
    state: np.ndarray, logical_qubits: list[cirq.Qid], physical_order: list[cirq.Qid]
) -> np.ndarray:
    embedded = np.zeros(2 ** len(physical_order), dtype=np.complex128)
    positions = {qubit: index for index, qubit in enumerate(physical_order)}
    for basis_index, amplitude in enumerate(state):
        physical_index = sum(
            ((basis_index >> (len(logical_qubits) - index - 1)) & 1)
            << (len(physical_order) - positions[qubit] - 1)
            for index, qubit in enumerate(logical_qubits)
        )
        embedded[physical_index] = amplitude
    return embedded


def _assert_measurement_based_equivalence(
    original: cirq.Circuit,
    transformed: cirq.Circuit,
    output_mapping: Mapping[cirq.Qid, cirq.Qid],
) -> None:
    logical_qubits = sorted(original.all_qubits())
    rng = np.random.default_rng(1234)
    initial_state = rng.normal(size=2 ** len(logical_qubits)) + 1j * rng.normal(
        size=2 ** len(logical_qubits)
    )
    initial_state /= np.linalg.norm(initial_state)
    expected_state = (
        cirq.Simulator()
        .simulate(
            original,
            qubit_order=logical_qubits,
            initial_state=initial_state,
        )
        .final_state_vector
    )
    expected_density_matrix = np.outer(expected_state, expected_state.conj())

    physical_order = sorted(transformed.all_qubits())
    embedded_state = _embed_initial_state(initial_state, logical_qubits, physical_order)
    output_indices = [
        physical_order.index(output_mapping.get(qubit, qubit)) for qubit in logical_qubits
    ]
    for seed in range(8):
        result = cirq.Simulator(seed=seed).simulate(
            transformed,
            qubit_order=physical_order,
            initial_state=embedded_state,
        )
        actual_density_matrix = cirq.density_matrix_from_state_vector(
            result.final_state_vector, indices=output_indices
        )
        np.testing.assert_allclose(actual_density_matrix, expected_density_matrix, atol=5e-5)


@pytest.mark.parametrize("basis", [cirq.Z, cirq.X])
def test_option_one_converts_group_to_equivalent_ppm(basis: cirq.Pauli) -> None:
    head, q1, q2 = cirq.LineQubit.range(3)
    cnots = (
        [cirq.CNOT(head, q1), cirq.CNOT(head, q2)]
        if basis is cirq.Z
        else [cirq.CNOT(q1, head), cirq.CNOT(q2, head)]
    )
    original = cirq.Circuit(cnots)

    transformed = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(original))

    ppm_tag = next(
        tag
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    )
    assert ppm_tag.group_basis is basis
    assert not any(
        isinstance(tag, CNOTMergeTag)
        for operation in transformed.all_operations()
        for tag in operation.tags
    )
    _assert_measurement_based_equivalence(original, transformed, {head: ppm_tag.head_output})


def test_option_one_reschedules_disjoint_single_qubit_gates() -> None:
    head, q1, q2 = cirq.LineQubit.range(3)
    original = cirq.Circuit(
        cirq.CNOT(head, q1),
        cirq.H(q1),
        cirq.H(q2),
        cirq.CNOT(head, q2),
    )

    transformed = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(original))

    ppm_tag = next(
        tag
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    )
    _assert_measurement_based_equivalence(original, transformed, {head: ppm_tag.head_output})


def test_option_two_recursively_processes_intervening_group() -> None:
    head, constrained, target = cirq.LineQubit.range(3)
    original = cirq.Circuit(
        cirq.CNOT(head, constrained),
        cirq.CNOT(constrained, target),
        cirq.CNOT(head, constrained),
    )
    tagged = cirq.Circuit(
        cirq.CNOT(head, constrained).with_tags(CNOTMergeTag(0, cirq.Z)),
        cirq.CNOT(constrained, target).with_tags(CNOTMergeTag(1, cirq.Z)),
        cirq.CNOT(head, constrained).with_tags(CNOTMergeTag(0, cirq.Z)),
    )

    transformed = convert_cnot_groups_to_ppms(tagged)

    ppm_tags = {
        tag.group_id: tag
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    }
    assert set(ppm_tags) == {0, 1}
    assert transformed.all_qubits() - original.all_qubits() == {
        tag.head_output for tag in ppm_tags.values()
    }
    _assert_measurement_based_equivalence(
        original,
        transformed,
        {head: ppm_tags[0].head_output, constrained: ppm_tags[1].head_output},
    )


def test_commuting_group_measurements_are_completed_before_shared_head_measurement() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    original = cirq.Circuit(cirq.CNOT(q0, q1), cirq.CNOT(q1, q2))
    tagged = cirq.Circuit(
        cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z)),
        cirq.CNOT(q1, q2).with_tags(CNOTMergeTag(1, cirq.Z)),
    )

    transformed = convert_cnot_groups_to_ppms(tagged)

    ppm_tags = {
        tag.group_id: tag
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    }
    _assert_measurement_based_equivalence(
        original,
        transformed,
        {q0: ppm_tags[0].head_output, q1: ppm_tags[1].head_output},
    )


@pytest.mark.parametrize("basis", [cirq.Z, cirq.X])
def test_interleaved_group_adds_cross_ppm_correction(basis: cirq.Pauli) -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    cnots = (
        [cirq.CNOT(q0, q1), cirq.CNOT(q1, q2), cirq.CNOT(q0, q1)]
        if basis is cirq.Z
        else [cirq.CNOT(q1, q0), cirq.CNOT(q2, q1), cirq.CNOT(q1, q0)]
    )
    original = cirq.Circuit(*cnots, strategy=cirq.InsertStrategy.NEW)
    tagged = identify_cnot_merge_groups(original)

    tagged_operations = list(tagged.all_operations())
    assert [
        next(tag for tag in operation.tags if isinstance(tag, CNOTMergeTag))
        for operation in tagged_operations
    ] == [
        CNOTMergeTag(0, basis),
        CNOTMergeTag(1, basis),
        CNOTMergeTag(0, basis),
    ]

    transformed = convert_cnot_groups_to_ppms(tagged)
    ppm_tags = {
        tag.group_id: tag
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    }
    correction_pauli = cirq.Z if basis is cirq.Z else cirq.X
    expected_cross_correction = correction_pauli(ppm_tags[0].head_output).with_classical_controls(
        ppm_tags[1].measurement_key
    )
    operations = list(transformed.all_operations())
    assert operations.count(expected_cross_correction) == 1

    _assert_measurement_based_equivalence(
        original,
        transformed,
        {q0: ppm_tags[0].head_output, q1: ppm_tags[1].head_output},
    )


def test_interleaved_group_can_move_right_past_single_qubit_cliffords() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    original = cirq.Circuit(
        cirq.CNOT(q0, q1),
        cirq.S(q1),
        cirq.H(q1),
        cirq.CNOT(q1, q2),
        cirq.CNOT(q0, q1),
        strategy=cirq.InsertStrategy.NEW,
    )

    transformed = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(original))

    ppm_tags = {
        tag.group_id: tag
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    }
    operations = list(transformed.all_operations())
    outer_ppm_index = next(
        index
        for index, operation in enumerate(operations)
        if cirq.measurement_key_names(operation) == {ppm_tags[0].measurement_key}
    )
    inner_ppm_index = next(
        index
        for index, operation in enumerate(operations)
        if cirq.measurement_key_names(operation) == {ppm_tags[1].measurement_key}
    )
    assert outer_ppm_index < operations.index(cirq.S(q1))
    assert operations.index(cirq.S(q1)) < operations.index(cirq.H(q1)) < inner_ppm_index

    expected_cross_correction = cirq.Z(ppm_tags[0].head_output).with_classical_controls(
        ppm_tags[1].measurement_key
    )
    assert operations.count(expected_cross_correction) == 1
    _assert_measurement_based_equivalence(
        original,
        transformed,
        {q0: ppm_tags[0].head_output, q1: ppm_tags[1].head_output},
    )


def test_nested_interleavings_propagate_ppm_frames_transitively() -> None:
    qubits = {
        name: cirq.NamedQubit(name)
        for name in ("control", "a", "b", "left", "middle", "right", "t3", "t2", "w", "v")
    }

    def tagged_cnot(group_id: int, control: str, target: str) -> cirq.Operation:
        return cirq.CNOT(qubits[control], qubits[target]).with_tags(CNOTMergeTag(group_id, cirq.Z))

    # Group 6's result frame crosses group 3, creating a new frame on ``a``.  That frame then
    # crosses group 0 and propagates through group 8 and the final Hadamard.  Independently,
    # group 3's head frame crosses the already-finalized group 7.
    tagged = cirq.Circuit(
        tagged_cnot(0, "control", "left"),
        tagged_cnot(3, "a", "middle"),
        tagged_cnot(6, "b", "t3"),
        tagged_cnot(3, "a", "b"),
        tagged_cnot(7, "b", "t2"),
        tagged_cnot(3, "a", "right"),
        cirq.H(qubits["b"]),
        tagged_cnot(0, "control", "a"),
        tagged_cnot(8, "a", "w"),
        tagged_cnot(0, "control", "v"),
        cirq.H(qubits["a"]),
        strategy=cirq.InsertStrategy.NEW,
    )

    transformed = convert_cnot_groups_to_ppms(tagged)
    ppm_tags = {
        tag.group_id: tag
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    }
    operations = list(transformed.all_operations())
    expected_transitive_corrections = (
        cirq.Z(ppm_tags[0].head_output).with_classical_controls(ppm_tags[6].measurement_key),
        cirq.X(ppm_tags[8].head_output).with_classical_controls(ppm_tags[6].measurement_key),
        cirq.Z(ppm_tags[7].head_output).with_classical_controls(ppm_tags[3].head_measurement_key),
        cirq.X(qubits["t2"]).with_classical_controls(ppm_tags[3].head_measurement_key),
    )
    assert all(operations.count(correction) == 1 for correction in expected_transitive_corrections)

    _assert_bell_free_equivalence(tagged, transformed)


def test_fallback_segment_frame_propagates_through_nested_ppms() -> None:
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    original = cirq.Circuit(
        cirq.CNOT(q3, q2),
        cirq.CNOT(q1, q3),
        cirq.CNOT(q2, q1),
        cirq.CNOT(q2, q0),
        cirq.CNOT(q2, q1),
        cirq.CNOT(q0, q2),
        strategy=cirq.InsertStrategy.NEW,
    )
    transformed = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(original))
    _assert_bell_free_equivalence(original, transformed)


def test_opposite_basis_measurements_preserve_noncommuting_order() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    original = cirq.Circuit(cirq.CNOT(q0, q1), cirq.CNOT(q2, q1))
    tagged = cirq.Circuit(
        cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z)),
        cirq.CNOT(q2, q1).with_tags(CNOTMergeTag(1, cirq.X)),
    )

    transformed = convert_cnot_groups_to_ppms(tagged)

    ppm_tags = {
        tag.group_id: tag
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    }
    _assert_measurement_based_equivalence(
        original,
        transformed,
        {q0: ppm_tags[0].head_output, q1: ppm_tags[1].head_output},
    )


def test_opposite_basis_order_conflict_is_resolved_with_fallback_pair() -> None:
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    original = cirq.Circuit(
        cirq.CNOT(q1, q3),
        cirq.CNOT(q2, q0),
        cirq.CNOT(q1, q2),
        cirq.CNOT(q3, q0),
        strategy=cirq.InsertStrategy.NEW,
    )
    transformed = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(original))
    _assert_bell_free_equivalence(original, transformed)


def test_multiple_fallback_pairs_resolve_time_constraint_dependency_cycle() -> None:
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    original = cirq.Circuit(
        cirq.CNOT(q1, q3),
        cirq.CNOT(q2, q0),
        cirq.CNOT(q0, q3),
        cirq.CNOT(q2, q1),
        cirq.CNOT(q2, q0),
        cirq.CNOT(q2, q0),
        cirq.CNOT(q2, q3),
        strategy=cirq.InsertStrategy.NEW,
    )
    transformed = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(original))
    _assert_bell_free_equivalence(original, transformed)


def test_scheduler_adds_fallback_pair_to_break_multi_group_cycle() -> None:
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    original = cirq.Circuit(
        cirq.CNOT(q3, q1),
        cirq.CNOT(q3, q1),
        cirq.CNOT(q0, q3),
        cirq.CNOT(q2, q0),
        cirq.CNOT(q0, q1),
        cirq.CNOT(q1, q0),
        cirq.CNOT(q0, q2),
        strategy=cirq.InsertStrategy.NEW,
    )
    transformed = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(original))
    _assert_bell_free_equivalence(original, transformed)


@pytest.mark.parametrize("basis", [cirq.Z, cirq.X])
def test_option_three_retains_unresolved_time_constraint(basis: cirq.Pauli) -> None:
    head, constrained = cirq.LineQubit.range(2)
    cnot = cirq.CNOT(head, constrained) if basis is cirq.Z else cirq.CNOT(constrained, head)
    original = cirq.Circuit(
        cnot,
        cirq.H(constrained),
        cnot,
        cirq.S(head),
        cirq.S(constrained),
    )
    transformed = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(original))
    _assert_bell_free_equivalence(original, transformed)


def test_no_groups_returns_unchanged_copy() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(q0), cirq.CZ(q0, q1))

    assert convert_cnot_groups_to_ppms(circuit) == circuit


def test_rejects_inconsistent_merge_metadata() -> None:
    q0, q1, q2 = cirq.LineQubit.range(3)
    mixed_basis = cirq.Circuit(
        cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z)),
        cirq.CNOT(q2, q0).with_tags(CNOTMergeTag(0, cirq.X)),
    )
    with pytest.raises(ValueError, match="multiple spider bases"):
        convert_cnot_groups_to_ppms(mixed_basis)

    missing_head = cirq.Circuit(
        cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z)),
        cirq.CNOT(q2, q1).with_tags(CNOTMergeTag(0, cirq.Z)),
    )
    with pytest.raises(ValueError, match="shared head"):
        convert_cnot_groups_to_ppms(missing_head)

    tagged_hadamard = cirq.Circuit(cirq.H(q0).with_tags(CNOTMergeTag(0, cirq.Z)))
    with pytest.raises(ValueError, match="attached to a CNOT"):
        convert_cnot_groups_to_ppms(tagged_hadamard)

    duplicate_tags = cirq.Circuit(
        cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z), CNOTMergeTag(1, cirq.Z))
    )
    with pytest.raises(ValueError, match="multiple merge tags"):
        convert_cnot_groups_to_ppms(duplicate_tags)

    split_head = cirq.Circuit(
        cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z)),
        cirq.CNOT(q0, q2).with_tags(CNOTMergeTag(1, cirq.Z)),
        cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z)),
    )
    with pytest.raises(ValueError, match="crosses a split"):
        convert_cnot_groups_to_ppms(split_head)


def test_fresh_names_skip_collisions() -> None:
    q0 = cirq.NamedQubit("PPM_0_Z_head")
    q1 = cirq.NamedQubit("data")
    circuit = cirq.Circuit(cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z)))
    names = ppm_ir._FreshNames(cirq.Circuit(cirq.measure(q0, key="ppm_0")))

    assert names.qubit("PPM_0_Z_head") == cirq.NamedQubit("PPM_0_Z_head_1")
    assert names.key("ppm_0") == "ppm_0_1"
    assert convert_cnot_groups_to_ppms(circuit) != circuit


def test_duplicate_scheduler_edges_are_ignored() -> None:
    left = ppm_ir.ScheduleNode("test", 0, 0)
    right = ppm_ir.ScheduleNode("test", 1, 1)
    edges: defaultdict[ppm_ir.ScheduleNode, set[ppm_ir.ScheduleNode]] = defaultdict(set)
    indegree: defaultdict[ppm_ir.ScheduleNode, int] = defaultdict(int)

    ppm_scheduling._add_edge(edges, indegree, left, right)
    ppm_scheduling._add_edge(edges, indegree, left, right)

    assert indegree[right] == 1


def test_terminal_input_measurements_are_remapped_and_preserved() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    original = cirq.Circuit(
        cirq.X(q0),
        cirq.CNOT(q0, q1),
        cirq.measure(q0, q1, key="result").with_tags("terminal-readout"),
        strategy=cirq.InsertStrategy.NEW,
    )

    transformed = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(original))

    ppm_tag = next(
        tag
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    )
    terminal_measurement = next(
        operation
        for operation in transformed.all_operations()
        if cirq.measurement_key_names(operation) == {"result"}
    )
    assert terminal_measurement.qubits == (ppm_tag.head_output, q1)
    assert "terminal-readout" in terminal_measurement.tags
    result = cirq.Simulator(seed=123).run(transformed, repetitions=20)
    np.testing.assert_array_equal(result.records["result"], np.ones((20, 1, 2)))


def test_terminal_measurement_preserved_when_group_is_retained() -> None:
    head, constrained = cirq.LineQubit.range(2)
    original = cirq.Circuit(
        cirq.CNOT(head, constrained),
        cirq.H(constrained),
        cirq.CNOT(head, constrained),
        cirq.measure(head, constrained, key="result"),
        strategy=cirq.InsertStrategy.NEW,
    )
    transformed = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(original))
    assert transformed == original


def test_measurement_must_terminate_input_qubit_lifetime() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    tagged_cnot = cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z))

    with pytest.raises(ValueError, match="terminate each measured qubit's lifetime"):
        convert_cnot_groups_to_ppms(
            cirq.Circuit(
                tagged_cnot,
                cirq.measure(q0),
                cirq.H(q0),
                strategy=cirq.InsertStrategy.NEW,
            )
        )


def test_reset_after_measurement_starts_fresh_qubit_lifetime() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    tagged_cnot = cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z))
    circuit = cirq.Circuit(
        cirq.X(q0),
        tagged_cnot,
        cirq.measure(q0, key="result"),
        cirq.reset(q0),
        cirq.X(q0),
        strategy=cirq.InsertStrategy.NEW,
    )

    transformed = convert_cnot_groups_to_ppms(separate_qubit_lifetimes(circuit))

    reset_operation = next(
        operation
        for operation in transformed.all_operations()
        if isinstance(operation.untagged.gate, cirq.ResetChannel)
    )
    reset_qubit = reset_operation.qubits[0]
    assert reset_qubit == cirq.NamedQubit("RESET_0")
    assert cirq.X(reset_qubit) in transformed.all_operations()

    ppm_tag = next(
        tag
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    )
    terminal_measurement = next(
        operation
        for operation in transformed.all_operations()
        if cirq.measurement_key_names(operation) == {"result"}
    )
    assert terminal_measurement.qubits == (ppm_tag.head_output,)
    assert reset_qubit not in terminal_measurement.qubits
    result = cirq.Simulator(seed=123).run(transformed, repetitions=20)
    np.testing.assert_array_equal(result.records["result"], np.ones((20, 1, 1)))


def test_reset_does_not_distort_ppm_scheduling_priorities() -> None:
    outer_head, reused, outer_left, before, after, outer_right, prefix_target = (
        cirq.LineQubit.range(7)
    )

    def tagged_cnot(group_id: int, control: cirq.Qid, target: cirq.Qid) -> cirq.Operation:
        return cirq.CNOT(control, target).with_tags(CNOTMergeTag(group_id, cirq.Z))

    circuit = cirq.Circuit(
        tagged_cnot(8, outer_head, outer_left),
        cirq.measure(reused, key="first_lifetime"),
        cirq.reset(reused),
        cirq.H(reused),
        cirq.CNOT(reused, prefix_target),
        cirq.H(reused),
        tagged_cnot(10, reused, before),
        tagged_cnot(8, outer_head, reused),
        tagged_cnot(11, reused, after),
        tagged_cnot(8, outer_head, outer_right),
        strategy=cirq.InsertStrategy.NEW,
    )

    transformed = convert_cnot_groups_to_ppms(separate_qubit_lifetimes(circuit))

    ppm_group_ids = {
        tag.group_id
        for operation in transformed.all_operations()
        for tag in operation.tags
        if isinstance(tag, PPMTag)
    }
    assert ppm_group_ids == {8, 10, 11}
    terminal_measurement = next(
        operation
        for operation in transformed.all_operations()
        if cirq.measurement_key_names(operation) == {"first_lifetime"}
    )
    reset_operation = next(
        operation
        for operation in transformed.all_operations()
        if isinstance(operation.untagged.gate, cirq.ResetChannel)
    )
    assert terminal_measurement.qubits == (reused,)
    assert reset_operation.qubits != (reused,)


def test_rejects_non_clifford_operations() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    tagged_cnot = cirq.CNOT(q0, q1).with_tags(CNOTMergeTag(0, cirq.Z))

    with pytest.raises(ValueError, match="Clifford input"):
        convert_cnot_groups_to_ppms(cirq.Circuit(tagged_cnot, cirq.T(q0)))


def _assert_bell_free_equivalence(original: cirq.Circuit, transformed: cirq.Circuit) -> None:
    successors = {
        tag.head_input: tag.head_output
        for op in transformed.all_operations()
        for tag in op.tags
        if isinstance(tag, PPMTag)
    }
    outputs = {}
    for logical in original.all_qubits():
        output = logical
        while output in successors:
            output = successors[output]
        outputs[logical] = output
    assert not any(
        isinstance(tag, CNOTMergeTag) for op in transformed.all_operations() for tag in op.tags
    )
    assert transformed.all_qubits() - original.all_qubits() == set(successors.values())
    _assert_measurement_based_equivalence(original, transformed, outputs)
