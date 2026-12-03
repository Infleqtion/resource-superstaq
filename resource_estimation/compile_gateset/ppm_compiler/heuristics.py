"""Replaceable preferences, deliberately separate from compiler correctness constraints.

Subclass a policy and override only the priorities you want to study. Lower keys win;
keys returned by each method must be mutually comparable. Ties have deterministic fallback
ordering. Policies cannot remove dependency edges or admit unsafe conversions.
There is no global conversion-count or space-time-volume optimality guarantee.

For example, reject larger conflicting groups first::

    class RejectLargestFirst(PPMSchedulingPolicy):
        def fallback_priority(self, group_id, member_count):
            return -member_count, group_id


    output = convert_cnot_groups_to_ppms(circuit, policy=RejectLargestFirst())

Legality checks remain independent of ranking policies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import ScheduleNode

Priority = tuple[float | str, ...]


class PPMSchedulingPolicy:
    """Rank ready events and choose which conflicting group to leave as CNOTs.

    Rejection is greedy, not a maximum-conversion or minimum-volume optimization.
    Smaller groups are rejected first, with stable group-ID tie breaking.
    """

    def ready_priority(self, node: ScheduleNode) -> Priority:
        """Prefer nodes nearest their original position, then kind and identifier."""
        return node.position, node.kind, node.identifier

    def fallback_priority(self, group_id: int, member_count: int) -> Priority:
        """Lower keys are rejected first when several groups conflict."""
        return member_count, group_id
