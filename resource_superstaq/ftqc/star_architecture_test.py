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
import typing

import cirq
import cirq_superstaq as css
import pytest
import qldpc
import sympy

import resource_superstaq.ftqc.estimate as est
import resource_superstaq.ftqc.lattice_surgery_primitives as lsp
import resource_superstaq.ftqc.layout as lyt
import resource_superstaq.ftqc.star_architecture as star
import resource_superstaq.typing as rst


@pytest.fixture
def bb_code() -> qldpc.codes.BBCode:
    x, y = sympy.Symbol("x"), sympy.Symbol("y")
    poly_a = 1 + y**3 + x * y**2 + x * y**4
    poly_b = 1 + y**4 + x**3 * y**5 + x**3 * y**3
    code = qldpc.codes.BBCode({x: 4, y: 7}, poly_a, poly_b)

    assert len(code) == 56
    assert code.dimension == 8

    return code


@pytest.fixture
def bicycle_architecture(bb_code: qldpc.codes.quantum.BBCode) -> star.BicycleChainArchitecture:
    return star.BicycleChainArchitecture(
        code=bb_code,
        syndrome_rounds=1,
        state_prep_repetition=1,
    )


def test_expected_name(bicycle_architecture: star.BicycleChainArchitecture) -> None:
    assert bicycle_architecture.__name__ == "BicycleChainSTAR"


def test_bicycle_clifford_costs(
    bicycle_architecture: star.BicycleChainArchitecture,
) -> None:
    arc = bicycle_architecture
    qubits = cirq.LineQubit.range(16)

    for gate in (lsp.BlockH(8), lsp.BlockS(8)):
        op = gate.on(*qubits[:8])
        assert arc.gate_cost(op) == {cirq.PhasedXZGate: 56}
        assert arc.moment_cost(op) == {cirq.PhasedXZGate: 1}
        assert arc.op_time(op) == pytest.approx(5.0)

    op = lsp.BlockCNOT(8).on(*qubits)

    assert arc.gate_cost(op) == {
        cirq.CZ: 56,
        cirq.PhasedXZGate: 112,
        css.MovementGate: 2,
    }

    assert arc.moment_cost(op) == {
        cirq.CZ: 1,
        cirq.PhasedXZGate: 2,
        css.MovementGate: 2,
    }

    assert arc.op_time(op) == pytest.approx(1010.27)


def test_bicycle_syndrome_extract_cost(
    bicycle_architecture: star.BicycleChainArchitecture,
) -> None:
    arc = bicycle_architecture
    qubits = cirq.LineQubit.range(8)
    op = lsp.BlockSyndromeExtract(8).on(*qubits)

    assert arc.gate_cost(op) == {
        cirq.PhasedXZGate: 952,
        cirq.CZ: 448,
        css.MovementGate: 8,
        cirq.MeasurementGate: 56,
        cirq.ResetChannel: 56,
    }
    assert arc.moment_cost(op) == {
        cirq.PhasedXZGate: 18,
        cirq.CZ: 8,
        css.MovementGate: 8,
        cirq.MeasurementGate: 1,
        cirq.ResetChannel: 1,
    }

    assert arc.op_time(op) == pytest.approx(5492.16)


def test_bicycle_permutation_cost(bicycle_architecture: star.BicycleChainArchitecture) -> None:
    arc = bicycle_architecture
    qubits = cirq.LineQubit.range(4)
    op = cirq.QubitPermutationGate([1, 2, 3, 0]).on(*qubits)

    assert arc.gate_cost(op) == {css.MovementGate: 2}
    assert arc.moment_cost(op) == {css.MovementGate: 2}
    assert arc.op_time(op) == pytest.approx(1000.00)


def test_bicycle_move_cost(
    bicycle_architecture: star.BicycleChainArchitecture,
) -> None:
    arc = bicycle_architecture
    qubits = cirq.LineQubit.range(4)
    op = css.MovementGate({0: 1, 1: 2, 2: 3, 3: 0}).on(*qubits)

    assert arc.gate_cost(op) == {css.MovementGate: 1}
    assert arc.moment_cost(op) == {css.MovementGate: 1}
    assert arc.op_time(op) == pytest.approx(500.00)


@pytest.mark.parametrize("basis", ("X", "Z"))
def test_bicycle_block_measure_cost(
    bicycle_architecture: star.BicycleChainArchitecture,
    basis: typing.Literal["X", "Z"],
) -> None:
    arc = bicycle_architecture
    qubits = cirq.LineQubit.range(8)
    op = lsp.BlockMeasure(8, basis).on(*qubits)

    expected_gate_cost: rst.GateCounts = {cirq.MeasurementGate: 56}
    expected_moment_cost: rst.GateCounts = {cirq.MeasurementGate: 1}
    expected_op_time = 1000.00
    if basis == "X":
        expected_gate_cost[cirq.PhasedXZGate] = 56
        expected_moment_cost[cirq.PhasedXZGate] = 1
        expected_op_time += 5.0

    assert arc.gate_cost(op) == expected_gate_cost
    assert arc.moment_cost(op) == expected_moment_cost
    assert arc.op_time(op) == pytest.approx(expected_op_time)

    bad_op = cirq.CNOT.on(*qubits[:2])
    with pytest.raises(TypeError, match="not an instance of BlockMeasure"):
        _ = arc.block_measure_cost(bad_op)  # type: ignore[arg-type]


def test_bicycle_reset_cost(
    bicycle_architecture: star.BicycleChainArchitecture,
) -> None:
    arc = bicycle_architecture
    qubits = cirq.LineQubit.range(8)
    op = lsp.BlockReset(8).on(*qubits)

    assert arc.gate_cost(op) == {cirq.ResetChannel: 56}
    assert arc.moment_cost(op) == {cirq.ResetChannel: 1}
    assert arc.op_time(op) == 400.00


@pytest.mark.parametrize("repetitions", (1, 3))
def test_rz_prep_cost(
    bb_code: qldpc.codes.BBCode,
    repetitions: int,
) -> None:
    arc = star.BicycleChainArchitecture(
        code=bb_code,
        syndrome_rounds=1,
        state_prep_repetition=repetitions,
    )

    qubits = cirq.LineQubit.range(8)
    op = lsp.BlockRzPrep(8, [0.1] * 8).on(*qubits)

    expected_gate_cost = {
        cirq.PhasedXZGate: 1608,
        cirq.CZ: 736,
        css.MovementGate: 16,
        cirq.MeasurementGate: 84,
        cirq.ResetChannel: 84,
    }

    expected_moment_cost = {
        cirq.PhasedXZGate: 44,
        cirq.CZ: 20,
        css.MovementGate: 16,
        cirq.MeasurementGate: 2,
        cirq.ResetChannel: 2,
    }

    assert arc.gate_cost(op) == {
        gate: count * repetitions for gate, count in expected_gate_cost.items()
    }

    assert arc.moment_cost(op) == {
        gate: count * repetitions for gate, count in expected_moment_cost.items()
    }

    assert arc.op_time(op) == pytest.approx(11025.4 * repetitions)


@pytest.mark.parametrize("rounds", (1, 3))
def test_syndrome_round_scaling(
    bb_code: qldpc.codes.BBCode,
    rounds: int,
) -> None:
    arc = star.BicycleChainArchitecture(
        code=bb_code,
        syndrome_rounds=rounds,
    )

    op = lsp.BlockSyndromeExtract(8).on(*cirq.LineQubit.range(8))

    assert arc.gate_cost(op)[cirq.CZ] == 448 * rounds
    assert arc.moment_cost(op)[cirq.CZ] == 8 * rounds
    assert arc.op_time(op) == pytest.approx(5492.16 * rounds)


def test_illegal_gate(
    bicycle_architecture: star.BicycleChainArchitecture,
) -> None:
    op = cirq.rx(0.1).on(cirq.LineQubit(0))

    with pytest.raises(ValueError, match="Gate not recognized"):
        bicycle_architecture.gate_cost(op)

    with pytest.raises(ValueError, match="Gate not recognized"):
        bicycle_architecture.moment_cost(op)

    with pytest.raises(ValueError, match="Gate not recognized"):
        bicycle_architecture.op_time(op)


def test_bicycle_primitive_circuit(
    bicycle_architecture: star.BicycleChainArchitecture,
) -> None:
    arc = bicycle_architecture
    qubits = cirq.LineQubit.range(16)
    block_a = qubits[:8]
    block_b = qubits[8:]

    circuit = cirq.Circuit(
        lsp.BlockH(8).on(*block_a),
        lsp.BlockCNOT(8).on(*qubits),
        lsp.BlockSyndromeExtract(8).on(*block_b),
        lsp.BlockMeasure(8, "X").on(*block_b),
    )

    assert arc.primitives.validate(circuit)

    total_time = sum(arc.op_time(op) for op in circuit.all_operations())

    assert total_time == pytest.approx(7512.43)


def test_bicycle_resource_estimator(
    bicycle_architecture: star.BicycleChainArchitecture,
) -> None:
    estimator = est.ResourceEstimator(bicycle_architecture)

    qubits = cirq.LineQubit.range(16)
    block_a = qubits[:8]
    block_b = qubits[8:]

    circuit = cirq.Circuit(
        lsp.BlockH(8).on(*block_a),
        lsp.BlockS(8).on(*block_b),
        lsp.BlockCNOT(8).on(*qubits),
        lsp.BlockSyndromeExtract(8).on(*block_b),
        lsp.BlockMeasure(8, "X").on(*block_b),
    )

    # This Layout is really just a dummy
    layout = lyt.Column(input_circuit=circuit)

    estimator.validate_circuit_ops(circuit)

    assert estimator.serial_circuit_cost(circuit, layout) == {
        cirq.PhasedXZGate: 1232,
        cirq.CZ: 504,
        css.MovementGate: 10,
        cirq.MeasurementGate: 112,
        cirq.ResetChannel: 56,
    }

    assert estimator.serial_circuit_time(circuit, layout) == pytest.approx(7517.43)

    assert estimator.parallel_circuit_time(circuit, layout) == pytest.approx(7512.43)

    assert estimator.parallel_circuit_cost(circuit, layout) == {
        cirq.PhasedXZGate: 22,
        cirq.CZ: 9,
        css.MovementGate: 10,
        cirq.MeasurementGate: 2,
        cirq.ResetChannel: 1,
    }
