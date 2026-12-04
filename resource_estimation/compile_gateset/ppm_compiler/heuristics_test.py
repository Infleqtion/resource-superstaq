import dataclasses

import cirq
import pytest

from resource_estimation.compile_gateset.ppm_compiler import (
    CNOTMergeTag,
    PPMSchedulingPolicy,
    PPMTag,
    ResourceStateTag,
    ScheduleNode,
)


def test_native_pauli_bases() -> None:
    q = cirq.LineQubit(0)
    assert CNOTMergeTag(0, cirq.Z).basis is cirq.Z
    assert PPMTag(0, cirq.X, q, q, (), "p", "h").group_basis is cirq.X
    assert ResourceStateTag(cirq.T, 0, 0, 1).basis is cirq.Z
    with pytest.raises(ValueError, match="basis"):
        CNOTMergeTag(0, cirq.Y)
    with pytest.raises(ValueError, match="basis"):
        PPMTag(0, cirq.Y, q, q, (), "p", "h")
    with pytest.raises(ValueError, match="basis"):
        ResourceStateTag(cirq.T, 0, 0, 1, basis=cirq.Y)


def test_policy_inputs_are_immutable_and_defaults_are_stable() -> None:
    node = ScheduleNode("ppm_measure", 1, 6)
    with pytest.raises(dataclasses.FrozenInstanceError):
        node.position = 0  # type: ignore[misc]
    policy = PPMSchedulingPolicy()
    assert policy.ready_priority(node) == (6, "ppm_measure", 1)
    assert policy.fallback_priority(1, 2) == (2, 1)
