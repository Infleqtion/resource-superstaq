from __future__ import annotations

import cirq
import pytest

from resource_estimation.compile_gateset.ppm_compiler import CNOTMergeTag, PPMSchedulingPolicy
from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import _extract_groups, _FreshNames, _WireMap
from resource_estimation.compile_gateset.ppm_compiler.ppm_scheduling import (
    UnresolvableSchedulingConflictError,
    _plan_schedule,
    _schedule_nodes,
)


def test_cycle_fallback_is_policy_controlled() -> None:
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
        _, selected, _ = _plan_schedule(ops, groups, policy=policy)
        assert set(selected) == expected
