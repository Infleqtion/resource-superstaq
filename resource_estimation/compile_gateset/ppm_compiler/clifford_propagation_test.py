from __future__ import annotations

import cirq
import numpy as np

from resource_estimation.compile_gateset.ppm_compiler import (
    PPMTag,
    propagate_single_qubit_cliffords,
)


def _ppm_tag(q0: cirq.Qid, q1: cirq.Qid) -> PPMTag:
    return PPMTag(0, cirq.Z, q0, q1, (), "ppm", "head")


def test_conjugates_ppm_corrections_and_terminal_measurement_basis() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.I(q1).with_tags(_ppm_tag(q0, q1)),
        cirq.H(q0),
        cirq.measure_single_paulistring(cirq.X(q0) * cirq.X(q1), key="ppm"),
        cirq.Z(q0).with_classical_controls("ppm"),
        cirq.measure(q0, key="result"),
        strategy=cirq.InsertStrategy.NEW,
    )

    transformed = propagate_single_qubit_cliffords(circuit)

    ppm_measurement = next(
        operation
        for operation in transformed.all_operations()
        if cirq.measurement_key_names(operation) == {"ppm"}
    )
    assert ppm_measurement.gate == cirq.PauliMeasurementGate([cirq.Z, cirq.X], key="ppm")
    assert cirq.X(q0).with_classical_controls("ppm") in transformed.all_operations()

    operations = list(transformed.all_operations())
    terminal_index = next(
        index
        for index, operation in enumerate(operations)
        if cirq.measurement_key_names(operation) == {"result"}
    )
    assert operations[terminal_index - 1] == cirq.H(q0)


def test_tracks_ppm_sign_and_drops_irrelevant_controlled_pauli_sign() -> None:
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.I(q1).with_tags(_ppm_tag(q0, q1)),
        cirq.S(q0),
        cirq.measure_single_paulistring(cirq.X(q0) * cirq.Z(q1), key="ppm"),
        cirq.X(q0).with_classical_controls("ppm"),
        cirq.measure(q0, key="result"),
        strategy=cirq.InsertStrategy.NEW,
    )

    transformed = propagate_single_qubit_cliffords(circuit)

    ppm_measurement = next(
        operation
        for operation in transformed.all_operations()
        if cirq.measurement_key_names(operation) == {"ppm"}
    )
    assert ppm_measurement.gate == cirq.PauliMeasurementGate(
        cirq.DensePauliString("YZ", coefficient=-1), key="ppm"
    )
    assert cirq.Y(q0).with_classical_controls("ppm") in transformed.all_operations()
    assert not any(
        operation == cirq.S(q0) or operation == cirq.S(q0) ** -1
        for operation in transformed.all_operations()
    )


def test_absorbs_measurement_sign_into_invert_mask() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.X(q), cirq.measure(q, key="result"))

    transformed = propagate_single_qubit_cliffords(circuit)

    assert list(transformed.all_operations()) == [
        cirq.MeasurementGate(1, key="result", invert_mask=(True,))(q)
    ]
    result = cirq.Simulator(seed=123).run(transformed, repetitions=10)
    np.testing.assert_array_equal(result.records["result"], np.ones((10, 1, 1)))


def test_emits_one_combined_clifford_on_unmeasured_output() -> None:
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(cirq.H(q), cirq.S(q), cirq.X(q))

    transformed = propagate_single_qubit_cliffords(circuit)

    operations = list(transformed.all_operations())
    assert len(operations) == 1
    cirq.testing.assert_allclose_up_to_global_phase(
        cirq.unitary(operations[0]), cirq.unitary(circuit), atol=1e-8
    )
