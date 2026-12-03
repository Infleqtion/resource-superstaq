from __future__ import annotations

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
    propagate_single_qubit_cliffords,
)
from resource_estimation.compile_gateset.ppm_compiler.ppm_conversion_test import _assert_bell_free_equivalence
from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import _extract_groups, _FreshNames, _WireMap
from resource_estimation.compile_gateset.ppm_compiler.ppm_scheduling import (
    UnresolvableSchedulingConflictError,
    _schedule_nodes,
)

if TYPE_CHECKING:
    from resource_estimation.compile_gateset.ppm_compiler import ScheduleNode


def test_repeated_operand_fallback_preserves_gates_tags_and_readouts() -> None:
    h, a, b, c = cirq.LineQubit.range(4)
    repeated = cirq.CNOT(h, a).with_tags("user", CNOTMergeTag(0, cirq.Z))
    independent = cirq.CNOT(b, c).with_tags(CNOTMergeTag(1, cirq.Z))
    source = cirq.Circuit(
        repeated,
        cirq.H(a),
        repeated,
        independent,
        cirq.measure(h, a, key="result").with_tags("readout"),
        strategy=cirq.InsertStrategy.NEW,
    )
    compiled = convert_cnot_groups_to_ppms(source)
    assert list(compiled.all_operations()).count(cirq.CNOT(h, a).with_tags("user")) == 2
    assert cirq.H(a) in compiled.all_operations()
    assert cirq.measure(h, a, key="result").with_tags("readout") in compiled.all_operations()
    assert {
        t.group_id for op in compiled.all_operations() for t in op.tags if isinstance(t, PPMTag)
    } == {1}
    assert source[0].operations == (repeated,)


def test_cycle_fallback_is_policy_controlled_and_preserves_channel() -> None:
    h0, h1, h2, a, b, c = cirq.LineQubit.range(6)

    def member(h: cirq.Qid, q: cirq.Qid, group: int) -> cirq.Operation:
        return cirq.CNOT(h, q).with_tags(CNOTMergeTag(group, cirq.Z))

    source = cirq.Circuit(
        member(h0, a, 0),
        cirq.H(a),
        member(h2, a, 2),
        member(h2, c, 2),
        cirq.H(c),
        member(h1, c, 1),
        member(h1, b, 1),
        cirq.H(b),
        member(h0, b, 0),
        strategy=cirq.InsertStrategy.NEW,
    )
    ops = list(source.all_operations())
    groups = _extract_groups(ops, _FreshNames(source))
    with pytest.raises(UnresolvableSchedulingConflictError):
        _schedule_nodes(ops, groups, _WireMap(groups), policy=PPMSchedulingPolicy())

    class RejectLast(PPMSchedulingPolicy):
        def fallback_priority(self, group_id: int, member_count: int) -> tuple[int]:
            return (-group_id,)

    for policy, expected in [(PPMSchedulingPolicy(), {1, 2}), (RejectLast(), set())]:
        compiled = convert_cnot_groups_to_ppms(source, policy=policy)
        converted = {
            t.group_id for op in compiled.all_operations() for t in op.tags if isinstance(t, PPMTag)
        }
        # Greedy rejection can expose more conflicts; it need not retain a maximal set.
        assert converted == expected
        _assert_bell_free_equivalence(source, compiled)


def test_duplicate_operands_rechecked_after_rejecting_head_split() -> None:
    h, a, b = cirq.LineQubit.range(3)
    source = cirq.Circuit(
        cirq.CNOT(h, a).with_tags(CNOTMergeTag(0, cirq.Z)),
        cirq.CNOT(a, b).with_tags(CNOTMergeTag(1, cirq.Z)),
        cirq.H(b),
        cirq.CNOT(a, b).with_tags(CNOTMergeTag(1, cirq.Z)),
        cirq.CNOT(h, a).with_tags(CNOTMergeTag(0, cirq.Z)),
        strategy=cirq.InsertStrategy.NEW,
    )
    result = convert_cnot_groups_to_ppms(source)
    assert list(result.all_operations()) == [op.untagged for op in source.all_operations()]


@pytest.mark.parametrize(("seed", "operation_count"), [*((i, 18) for i in range(40)), (45, 24)])
@pytest.mark.parametrize("latest_first", [False, True])
def test_random_mixed_ppm_cnot_circuits_preserve_channel(
    seed: int, operation_count: int, latest_first: bool
) -> None:
    class ReadyOrder(PPMSchedulingPolicy):
        def ready_priority(self, node: ScheduleNode) -> tuple[int]:
            return (-node.position if latest_first else node.position,)

    rng = np.random.default_rng(seed)
    q = cirq.LineQubit.range(4)
    ops = []
    for _ in range(operation_count):
        a, b = rng.choice(4, 2, replace=False)
        ops.append([cirq.CNOT(q[a], q[b]), cirq.H(q[a]), cirq.S(q[a])][rng.integers(3)])
    source = cirq.Circuit(ops, strategy=cirq.InsertStrategy.NEW)
    compiled = convert_cnot_groups_to_ppms(identify_cnot_merge_groups(source), policy=ReadyOrder())
    _assert_bell_free_equivalence(source, compiled)
    _assert_bell_free_equivalence(source, propagate_single_qubit_cliffords(compiled))
