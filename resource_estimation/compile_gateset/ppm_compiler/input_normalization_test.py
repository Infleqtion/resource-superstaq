from __future__ import annotations

import cirq
import numpy as np

from resource_estimation.compile_gateset.ppm_compiler import separate_qubit_lifetimes


def test_split_preserves_moments_tags_keys_and_controls() -> None:
    q, other = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.Moment([cirq.X(q)]),
        cirq.Moment([cirq.measure(q, key="first").with_tags("readout")]),
        cirq.Moment([cirq.reset(q).with_tags("prepare")]),
        cirq.Moment([cirq.X(q).with_classical_controls("first"), cirq.H(other)]),
        cirq.Moment([cirq.measure(q, key="second")]),
        cirq.Moment([cirq.reset(q)]),
        cirq.Moment([cirq.measure(q, key="third")]),
    )
    transformed = separate_qubit_lifetimes(circuit)
    fresh0, fresh1 = cirq.NamedQubit("RESET_0"), cirq.NamedQubit("RESET_1")
    assert len(transformed) == len(circuit)
    assert transformed[1] == circuit[1]
    assert transformed[2] == cirq.Moment([cirq.reset(fresh0).with_tags("prepare")])
    assert transformed[3] == cirq.Moment(
        [cirq.X(fresh0).with_classical_controls("first"), cirq.H(other)]
    )
    assert transformed[6] == cirq.Moment([cirq.measure(fresh1, key="third")])
    assert separate_qubit_lifetimes(transformed) == transformed
    for candidate in (circuit, transformed):
        samples = cirq.Simulator().run(candidate, repetitions=4)
        for key, expected in (("first", 1), ("second", 1), ("third", 0)):
            np.testing.assert_array_equal(samples.measurements[key], np.full((4, 1), expected))


def test_initial_reset_and_untouched_wires_are_not_split() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.reset(q), cirq.H(q), cirq.measure(q, key="m"))
    assert separate_qubit_lifetimes(circuit) == circuit
    assert separate_qubit_lifetimes(cirq.Circuit()) == cirq.Circuit()


def test_new_names_avoid_existing_qubits() -> None:
    q, reserved = cirq.LineQubit(0), cirq.NamedQubit("RESET_0")
    circuit = cirq.Circuit(cirq.I(reserved), cirq.measure(q), cirq.reset(q))
    transformed = separate_qubit_lifetimes(circuit)
    assert transformed.all_qubits() == {q, reserved, cirq.NamedQubit("RESET_1")}


def test_conditional_reset_does_not_create_unconditional_lifetime() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.measure(q, key="m"), cirq.reset(q).with_classical_controls("m"))
    assert separate_qubit_lifetimes(circuit) == circuit


def test_joint_measurement_splits_only_reset_wire() -> None:
    a, b = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.measure(a, b, key="m"), cirq.reset(a), cirq.X(a), cirq.Z(b))
    transformed = separate_qubit_lifetimes(circuit)
    assert cirq.measure(a, b, key="m") in transformed.all_operations()
    assert cirq.X(cirq.NamedQubit("RESET_0")) in transformed.all_operations()
    assert cirq.Z(b) in transformed.all_operations()


def test_reset_preserves_qid_dimension() -> None:
    q = cirq.LineQid(0, dimension=3)
    circuit = cirq.Circuit(cirq.measure(q), cirq.reset(q))
    transformed = separate_qubit_lifetimes(circuit)
    assert cirq.reset(cirq.NamedQid("RESET_0", dimension=3)) in transformed.all_operations()
