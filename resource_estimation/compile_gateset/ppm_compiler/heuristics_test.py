import cirq
import pytest

from resource_estimation.compile_gateset.ppm_compiler import CNOTMergeTag, PPMTag, ResourceStateTag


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
