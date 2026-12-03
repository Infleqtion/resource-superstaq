from __future__ import annotations

import cirq

from resource_estimation.compile_gateset.ppm_compiler import CNOTMergeTag
from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import _extract_groups, _FreshNames
from resource_estimation.compile_gateset.ppm_compiler.ppm_scheduling import _plan_schedule


def test_fallback_rejects_only_groups_on_a_cycle() -> None:
    """A group downstream of the cycle must be kept even if the policy ranks it first."""
    h0, h1, h2, a, b, c, h3 = cirq.LineQubit.range(7)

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
        member(h3, a, 3),  # Single-member group, so the default policy ranks it first.
        strategy=cirq.InsertStrategy.NEW,
    )
    ops = list(source.all_operations())
    groups = _extract_groups(ops, _FreshNames(source))
    _, selected, _ = _plan_schedule(ops, groups)
    assert set(selected) == {1, 2, 3}
