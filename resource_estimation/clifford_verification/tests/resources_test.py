# Copyright 2026 Infleqtion
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

from collections.abc import Sequence

import cirq
import numpy as np
import pytest
import sympy

from resource_estimation.clifford_verification import cliffords_equal
from resource_estimation.clifford_verification.resources import NonCliffordError, NotCertifiedError
from resource_estimation.compile_gateset.ppm_compiler import ResourceStateTag


def tagged_t(qubit: cirq.Qid, *, dagger: bool = False) -> cirq.Operation:
    gate = cirq.T ** (-1 if dagger else 1)
    return cirq.I(qubit).with_tags(ResourceStateTag(gate, 0, 0, 1))


def test_tagged_resources() -> None:
    a, b = cirq.LineQubit.range(2)
    for dagger in (False, True):
        assert cliffords_equal(
            cirq.Circuit(tagged_t(a, dagger=dagger)), cirq.Circuit(tagged_t(b, dagger=dagger))
        )


def test_numerical_preparations_are_rejected() -> None:
    a = cirq.LineQubit(0)
    preparation = cirq.StatePreparationChannel(np.array([1, np.exp(1j * np.pi / 4)]))
    with pytest.raises(ValueError, match="ResourceStateTag"):
        cliffords_equal(cirq.Circuit(preparation(a)), cirq.Circuit(tagged_t(a)))


def test_non_cliffords_are_not_preparations() -> None:
    a, b, c = cirq.LineQubit.range(3)
    for operation in (
        cirq.T(a),
        cirq.CCZ(a, b, c),
        cirq.rx(0.123)(a),
        cirq.T(a).with_classical_controls("m"),
    ):
        with pytest.raises(NonCliffordError, match="called with non-Cliffords"):
            cliffords_equal(cirq.Circuit(operation), cirq.Circuit())
    with pytest.raises(NonCliffordError, match="non-Cliffords"):
        cliffords_equal(
            cirq.Circuit(cirq.reset(a), cirq.H(a), cirq.T(a)), cirq.Circuit(tagged_t(a))
        )


def test_not_certified_and_preparation_validation() -> None:
    a = cirq.LineQubit(0)
    with pytest.raises(NotCertifiedError, match="preparations"):
        cliffords_equal(cirq.Circuit(tagged_t(a)), cirq.Circuit(tagged_t(a, dagger=True)))
    # S maps T-dagger to T, but the conservative preparation matcher does not certify it.
    with pytest.raises(NotCertifiedError):
        cliffords_equal(
            cirq.Circuit(tagged_t(a)), cirq.Circuit(tagged_t(a, dagger=True), cirq.S(a))
        )
    with pytest.raises(NotCertifiedError, match="open-resource"):
        cliffords_equal(cirq.Circuit(tagged_t(a)), cirq.Circuit(tagged_t(a), cirq.Z(a)))
    for prefix in (cirq.X(a), cirq.reset(a), tagged_t(a)):
        with pytest.raises(ValueError, match="first use"):
            cliffords_equal(cirq.Circuit(prefix, tagged_t(a)), cirq.Circuit(tagged_t(a)))
    with pytest.raises(ValueError, match="Unsupported resource"):
        cliffords_equal(
            cirq.Circuit(cirq.I(a).with_tags(ResourceStateTag(cirq.Z ** sympy.Symbol("theta"), 0, 0, 1))), cirq.Circuit()
        )


def test_resource_ghz_rewrite() -> None:
    a, ao, b, bo, r = map(cirq.NamedQubit, ["a_in", "a_out", "b_in", "b_out", "resource"])
    import sympy

    original = cirq.Circuit(
        tagged_t(r), cirq.CNOT(a, b), cirq.CNOT(b, r), cirq.CNOT(a, b), cirq.measure(r, key="s")
    )
    optimized = cirq.Circuit(
        tagged_t(r),
        cirq.reset(ao),
        cirq.reset(bo),
        cirq.measure_single_paulistring(cirq.X(b) * cirq.X(bo) * cirq.X(r), key="q"),
        cirq.measure_single_paulistring(cirq.X(a) * cirq.X(ao) * cirq.X(b) * cirq.X(bo), key="p"),
        cirq.measure(a, key="m"),
        cirq.measure(b, key="n"),
        cirq.measure(r, key="l"),
        cirq.Z(ao).with_classical_controls(sympy.Xor(sympy.Symbol("p"), sympy.Symbol("q"))),
        cirq.Z(bo).with_classical_controls("q"),
        cirq.X(ao).with_classical_controls("m"),
        cirq.X(bo).with_classical_controls("n"),
    )
    assert cliffords_equal(original, optimized)


def resource_markers(
    gate: cirq.Gate,
    qubits: Sequence[cirq.Qid],
    resource_id: int = 0,
    bases: tuple[cirq.Pauli, ...] | None = None,
) -> list[cirq.Operation]:
    bases = bases or (cirq.Z,) * len(qubits)
    return [
        cirq.I(q).with_tags(ResourceStateTag(gate, resource_id, i, len(qubits), basis=bases[i]))
        for i, q in enumerate(qubits)
    ]


def test_ccz_compiler_groups_and_clifford_rewrite() -> None:
    from resource_estimation.compile_gateset.ppm_compiler.resource_state_injection import (
        replace_resource_gates,
    )

    a, b, c = cirq.LineQubit.range(3)
    compiled = replace_resource_gates(cirq.Circuit(cirq.CCZ(a, b, c)))
    rewritten = cirq.Circuit()
    for moment in compiled:
        for op in moment:
            if op.gate == cirq.CNOT:
                control, target = op.qubits
                rewritten.append([cirq.H(target), cirq.CZ(control, target), cirq.H(target)])
            else:
                rewritten.append(op)
    assert cliffords_equal(compiled, rewritten)


def test_group_ids_and_marker_order_do_not_affect_matching() -> None:
    from resource_estimation.clifford_verification.resources import extract_resources

    a, b, c, t = cirq.LineQubit.range(4)
    # Non-default leg ordering must survive extraction. T and CCZ IDs are local.
    left = cirq.Circuit(resource_markers(cirq.CCZ, (c, a, b), 7), resource_markers(cirq.T, (t,), 8))
    right = cirq.Circuit(
        resource_markers(cirq.T, (t,), 90),
        list(reversed(resource_markers(cirq.CCZ, (c, a, b), 91))),
    )
    _, groups = extract_resources(left)
    assert next(group for group in groups if group.state.gate == cirq.CCZ).qubits == (c, a, b)
    assert cliffords_equal(left, right)
    changed = right + cirq.Circuit(cirq.Z(a))
    with pytest.raises(NotCertifiedError, match="open-resource"):
        cliffords_equal(left, changed)


def test_group_structure_and_basis_must_match() -> None:
    a, b, c = cirq.LineQubit.range(3)
    ccz = cirq.Circuit(resource_markers(cirq.CCZ, (a, b, c)))
    independent = cirq.Circuit(
        resource_markers(cirq.T, (a,), 1),
        resource_markers(cirq.T, (b,), 2),
        resource_markers(cirq.T, (c,), 3),
    )
    changed_basis = cirq.Circuit(resource_markers(cirq.CCZ, (a, b, c), bases=(cirq.Z, cirq.Z, cirq.X)))
    for other in (independent, changed_basis):
        with pytest.raises(NotCertifiedError, match="preparations"):
            cliffords_equal(ccz, other)


def test_y_basis_declarations_match_without_simulating_preparations() -> None:
    a, b, c = cirq.LineQubit.range(3)
    bases = (cirq.Z, cirq.Y, cirq.X)
    left = cirq.Circuit(resource_markers(cirq.CCZ, (a, b, c), 7, bases))
    right = cirq.Circuit(resource_markers(cirq.CCZ, (a, b, c), 91, bases))
    assert cliffords_equal(left, right)
    different = cirq.Circuit(
        resource_markers(cirq.CCZ, (a, b, c), 91, (cirq.Z, cirq.Z, cirq.X))
    )
    with pytest.raises(NotCertifiedError, match="preparations"):
        cliffords_equal(left, different)


def test_mixed_basis_resource_preserves_leg_order() -> None:
    a, b, c = cirq.LineQubit.range(3)
    bases = (cirq.Z, cirq.Z, cirq.X)
    left = cirq.Circuit(resource_markers(cirq.CCX, (a, b, c), bases=bases))
    right = cirq.Circuit(resource_markers(cirq.CCX, (c, b, a), 44, bases))
    # Swap restores the original ordered resource wires at the outputs.
    assert cliffords_equal(left, right + cirq.Circuit(cirq.SWAP(a, c)))
    with pytest.raises(NotCertifiedError, match="open-resource"):
        cliffords_equal(left, right)


@pytest.mark.parametrize("problem", ["missing", "duplicate", "inconsistent", "controlled"])
def test_malformed_resource_groups(problem: str) -> None:
    a, b, c = cirq.LineQubit.range(3)
    markers = resource_markers(cirq.CCZ, (a, b, c))
    if problem == "missing":
        markers.pop()
    elif problem == "duplicate":
        markers[2] = cirq.I(c).with_tags(ResourceStateTag(cirq.CCZ, 0, 1, 3))
    elif problem == "inconsistent":
        markers[2] = cirq.I(c).with_tags(ResourceStateTag(cirq.CCZ ** 0.5, 0, 2, 3))
    else:
        markers[2] = cirq.I(c).with_tags(
            ResourceStateTag(cirq.CCZ, 0, 2, 3, classical_controls=(cirq.KeyCondition(cirq.MeasurementKey("m")),))
        )
    with pytest.raises(ValueError):
        cliffords_equal(cirq.Circuit(markers), cirq.Circuit(markers))
