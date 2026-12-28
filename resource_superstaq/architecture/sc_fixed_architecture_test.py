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
import collections
import math

import cirq
import pytest

import resource_superstaq.ftqc.codepatch as cpa
import resource_superstaq.ftqc.distil as dst
import resource_superstaq.ftqc.layout as lyt
import resource_superstaq.ftqc.logical_code_primitives as lcp
import resource_superstaq.ftqc.stim_functions as stf
import resource_superstaq.typing as rst

from . import architecture, sc_fixed_architecture


@pytest.fixture
def lattice_architecture() -> sc_fixed_architecture.DefaultLattice:
    return sc_fixed_architecture.DefaultLattice()


def test_architecture_exceptions(
    lattice_architecture: sc_fixed_architecture.DefaultLattice,
) -> None:
    with pytest.raises(ValueError, match="Cultivation cost"):
        bad_cult = rst._require_gate_operation(lcp.Cultivate(1).on(cirq.GridQubit(0, 0)))
        _ = lattice_architecture.cultivate_cost(bad_cult)


def test_architecture_uses_surface_code_patch(
    lattice_architecture: sc_fixed_architecture.DefaultLattice,
) -> None:
    assert isinstance(lattice_architecture.patch, cpa.RotatedSurfaceCodePatch)
    assert lattice_architecture.patch.code_params == (49, 1, 7)
    assert len(lattice_architecture.patch.logical_qubits) == 1


def test_architecture_rejects_even_code_distance() -> None:
    with pytest.raises(ValueError, match="CodePatches must be odd distance"):
        sc_fixed_architecture.DefaultLattice(d=4)


def test_inplace_exact(lattice_architecture: sc_fixed_architecture.DefaultLattice) -> None:
    # TODO: Brainstorm a better way to test this feature
    actual_op_cost = lattice_architecture.cultivate_cost(
        rst._require_gate_operation(lcp.Cultivate(math.pi / 2).on(cirq.GridQubit(0, 0))),
    )
    # Tests that the parallel gates are counted correctly
    se_moment_cost = collections.Counter(
        architecture._syndrome_extract_cost(
            rounds=4, num_logical_qubits=1, patch=lattice_architecture.patch
        ).moment_cost
    )
    expected_Y_moment_cost = collections.Counter(
        {cirq.PhasedXZGate: 10, cirq.CZ: 10, cirq.MeasurementGate: 2, cirq.ResetChannel: 2}
    )  # Includes both pieces
    expected_moment_cost = expected_Y_moment_cost + se_moment_cost
    assert expected_moment_cost == actual_op_cost.moment_cost

    # Tests that the serial gates are counted correctly
    # It does continue the assumption that we can just use a syndrome extraction cycle to approximate the total cost
    se_gate_cost = collections.Counter(
        architecture._syndrome_extract_cost(
            rounds=4, num_logical_qubits=1, patch=lattice_architecture.patch
        ).gate_cost
    )
    expected_Y_gate_cost = collections.Counter(
        architecture._syndrome_extract_cost(
            rounds=4, num_logical_qubits=1, patch=lattice_architecture.patch
        ).gate_cost
    )
    expected_gate_cost = expected_Y_gate_cost + se_gate_cost + expected_Y_gate_cost
    expected_gate_cost += {cirq.CZ: 2 * (7 - 1)}
    assert actual_op_cost.gate_cost == expected_gate_cost


def test_illegal_gate(lattice_architecture: sc_fixed_architecture.DefaultLattice) -> None:
    illegal_gate = cirq.Rx(rads=2).on(cirq.LineQubit(0))
    with pytest.raises(ValueError, match="Gate not recognized"):
        _ = lattice_architecture.gate_cost(illegal_gate)


@pytest.mark.parametrize("d", (3, 5, 7))
def test_lattice_gate_costs(d: int) -> None:
    # Test that gate costs are exact for lattice architectures

    arc = sc_fixed_architecture.DefaultLattice(d=d)
    qubit_a, qubit_b, qubit_c = (
        cirq.GridQubit(0, 0),
        cirq.GridQubit(0, 1),
        cirq.GridQubit(1, 1),
    )

    # Check Merge on two qubits
    op = lcp.Merge(2, smooth=True).on(qubit_a, qubit_b)
    cost = arc.gate_cost(op)
    expected_cz_cost = d * (
        2 * (d - 1) ** 2 * 4 + 2 * (3 * (d // 2)) * 2 + 1 * (2 * (d - 1)) * 4 + 1 * 2 * 2
    )
    num_full_z_stabs = (d - 1) ** 2 + d - 1  # Two full patches plus one buffer zone
    num_full_x_stabs = num_full_z_stabs  # Only partials will be different
    num_partial_z_stabs = 2 * (d // 2)  # No partials in buffer zone since merge is smooth
    num_partial_x_stabs = (
        2 * num_partial_z_stabs + 2
    )  # Two extras in the buffer zone since merge is smooth

    expected_single_qubit_cost = d * (  # d rounds repetition
        2 * num_full_z_stabs
        + 2 * num_partial_z_stabs
        + 8 * num_full_x_stabs
        + 6 * num_partial_x_stabs
    )
    expected_measurement_cost = d * (
        2
        * (  # Measures from endpoint patches (2 endpoints)
            (d - 1) ** 2  # 1 from each full stabilizer
            + (3 * (d // 2))  # 1 from each partial stabilizer
        )
        + 1
        * (  # Measurements from buffer zones (1 buffer zone)
            2 * (d - 1) + 1 * 2  # 1 from each full stabilizer  # 1 from each partial stabilizer
        )
    )
    expected_reset_cost = expected_measurement_cost

    assert cost[cirq.CZ] == expected_cz_cost
    assert cost[cirq.MeasurementGate] == expected_measurement_cost
    assert cost[cirq.ResetChannel] == expected_reset_cost
    assert cost[cirq.PhasedXZGate] == expected_single_qubit_cost

    # Check Merge on three qubits
    op = lcp.Merge(3, smooth=True).on(qubit_a, qubit_b, qubit_c)
    cost = arc.gate_cost(op)
    expected_cz_cost += d * (4 * (d - 1) ** 2 + 4 * (d - 1) * 2 + +2 * (d // 2) * 2 + 4)
    expected_measurement_cost += d * ((d - 1) ** 2 + (d - 1) * 2 + 2 * (d // 2) + 2)
    expected_reset_cost = expected_measurement_cost
    expected_single_qubit_cost += d * (
        5 * (d - 1) ** 2  # Extra Rzs from full stabilizers in intermediate patch
        + 2 * (d - 1)  # Rzs from full Z stabilizers in buffer
        + 8 * (d - 1)  # Rzs from full X stabilizers in buffer
        + 12  # Rzs from partial X stabilizers in buffer
        + 6 * 2 * (d // 2)  # Rzs from partial X stabilizers in intermediate patch
    )
    assert cost[cirq.CZ] == expected_cz_cost
    assert cost[cirq.MeasurementGate] == expected_measurement_cost
    assert cost[cirq.ResetChannel] == expected_reset_cost
    assert cost[cirq.PhasedXZGate] == expected_single_qubit_cost

    # Check Split
    op = lcp.Split([1, 1], smooth=True).on(qubit_a, qubit_b)
    cost = arc.gate_cost(op)
    expected_cost: rst.GateCounts = {
        cirq.MeasurementGate: 2 * arc.d + 1,
        cirq.PhasedXZGate: math.ceil((2 * arc.d + 1) / 2),
    }
    assert cost == expected_cost

    op = lcp.Split([1, 1], smooth=False).on(qubit_a, qubit_b)
    cost = arc.gate_cost(op)
    expected_cost = {cirq.MeasurementGate: 2 * d + 1}
    assert cost == expected_cost

    # Check Cultivate

    op = lcp.Cultivate(math.pi / 4).on(qubit_a)
    cost = arc.gate_cost(op)
    if d < 7:
        with pytest.warns(UserWarning, match="Returning result for d=7"):
            cost = arc.gate_cost(op)
            expected_cost = stf.cultivate(dsurface=d, fault_distance=3).serial
    else:
        cost = arc.gate_cost(op)
        expected_cost = stf.cultivate(dsurface=d, fault_distance=3).serial
    assert expected_cost == cost

    # Check Syndrome Extract on one qubit
    op = lcp.SyndromeExtract(1, arc.d).on(qubit_a)
    cost = arc.gate_cost(op)
    full_stabilizers = (d - 1) ** 2
    partial_stabilizers = 4 * (d // 2)
    czs_per_syndrome_extract = (4 * full_stabilizers) + (2 * partial_stabilizers)
    single_qubit_gates_per_syndrome_extract = 12 * (full_stabilizers // 2) + 8 * (
        partial_stabilizers // 2
    )
    measures_per_syndrome_extract = full_stabilizers + partial_stabilizers
    resets_per_syndrome_extract = measures_per_syndrome_extract
    # Where do these numbers come from?
    # GR Rz GR C C C C GR Rz GR M  <---X Stabilizer (full)
    # GR    GR Z | | | GR    GR
    # GR    GR   Z | | GR    GR
    # GR    GR     Z | GR    GR
    # GR    GR       Z GR    GR
    # GR    GR         GR    GR
    # GR Rz GR C C C C GR Rz GR M  <---Z Stabilizer (full)
    # GR Rz GR Z | | | GR Rz GR
    # GR Rz GR   Z | | GR Rz GR
    # GR Rz GR     Z | GR Rz GR
    # GR Rz GR       Z GR Rz GR
    # GR Rz GR C C     GR Rz GR M  <---X Stabilizer (partial)
    # GR    GR Z |     GR    GR
    # GR    GR   Z     GR    GR
    # GR Rz GR C C     GR Rz GR M  <---Z Stabilizer (partial)
    # GR Rz GR Z |     GR Rz GR
    # GR Rz GR   Z     GR Rz GR
    # For the whole stabilizer, there are only 4 GR gates
    # The number of measurements is equal to the total number of stabilizers
    # The number of CZ gates is equal to 4 times the number of full stabilizers plus 3 times the number of partial stabilizers
    # The number of Rz gates is equal to (10 + 2) times the number of full stabilizers plus (6 + 2) times the number of partial stabilizers
    # If we assume `d` rounds of error correction, we simply multiply these numbers by `d`
    expected_cost = {
        cirq.CZ: czs_per_syndrome_extract * d,
        cirq.MeasurementGate: measures_per_syndrome_extract * d,
        cirq.PhasedXZGate: single_qubit_gates_per_syndrome_extract * d,
        cirq.ResetChannel: resets_per_syndrome_extract * d,
    }
    assert cost == expected_cost

    # Check simple gates
    ops_with_expectations = [
        (cirq.I.on(qubit_a), {}),
        (cirq.Z.on(qubit_a), {}),
        (cirq.X.on(qubit_a), {}),
        (
            cirq.MeasurementGate(1).on(qubit_a),
            {cirq.MeasurementGate: arc.patch.num_data_qubits},
        ),
    ]
    for op, expectation in ops_with_expectations:
        cost = arc.gate_cost(op)
        assert expectation == cost


def test_self_returns(lattice_architecture: sc_fixed_architecture.DefaultLattice) -> None:
    # TODO: There are no self-returns anymore so this function is not well named
    qubit_a, qubit_b = cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)
    ops_and_expectations = [
        (cirq.ResetChannel().on(qubit_a), {cirq.ResetChannel: 97}),
        (lcp.ErrorCorrect(1).on(qubit_a), {}),
        (lcp.ErrorCorrect(2).on(qubit_a, qubit_b), {}),
    ]
    for op, expectation in ops_and_expectations:
        cost = lattice_architecture.gate_cost(op)
        assert expectation == cost


def test_lattice_moment_costs(lattice_architecture: sc_fixed_architecture.DefaultLattice) -> None:
    # Test that all primitives have correct moment costs
    op = lcp.Cultivate(math.pi / 4).on(cirq.GridQubit(0, 0))
    cost = lattice_architecture.moment_cost(op=op)

    op = cirq.H.on(cirq.GridQubit(0, 0))
    cost = lattice_architecture.moment_cost(op)
    assert cost == {
        cirq.CZ: 2 * (4 * lattice_architecture.patch.d),
        cirq.PhasedXZGate: 2 * (2 * lattice_architecture.patch.d) + 1,
        cirq.MeasurementGate: 2 * (lattice_architecture.patch.d) + 2,
        cirq.ResetChannel: 2 * lattice_architecture.patch.d + 2,
    }

    op = lcp.SyndromeExtract(1, lattice_architecture.patch.d).on(cirq.GridQubit(0, 0))
    cost = lattice_architecture.moment_cost(op)
    assert cost == {
        cirq.CZ: 4 * lattice_architecture.patch.d,
        cirq.PhasedXZGate: 2 * lattice_architecture.patch.d,
        cirq.MeasurementGate: lattice_architecture.patch.d,
        cirq.ResetChannel: lattice_architecture.patch.d,
    }

    op = lcp.Merge(2).on(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    cost = lattice_architecture.moment_cost(op)
    assert cost == {
        cirq.CZ: 4 * lattice_architecture.patch.d,
        cirq.PhasedXZGate: 2 * lattice_architecture.patch.d,
        cirq.MeasurementGate: lattice_architecture.patch.d,
        cirq.ResetChannel: lattice_architecture.patch.d,
    }

    op = cirq.X.on(cirq.GridQubit(0, 0))
    cost = lattice_architecture.moment_cost(op)
    assert cost == {}

    op = cirq.Z.on(cirq.GridQubit(0, 0))
    cost = lattice_architecture.moment_cost(op)
    assert cost == {}

    op = cirq.ResetChannel().on(cirq.GridQubit(0, 0))
    cost = lattice_architecture.moment_cost(op)
    assert cost == {cirq.ResetChannel: 1}

    op = cirq.MeasurementGate(1).on(cirq.GridQubit(0, 0))
    cost = lattice_architecture.moment_cost(op)
    assert cost == {cirq.MeasurementGate: 1}

    op = cirq.I.on(cirq.GridQubit(0, 0))
    cost = lattice_architecture.moment_cost(op)
    assert cost == {}

    op = lcp.Split([1, 1]).on(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    cost = lattice_architecture.moment_cost(op)
    assert cost == {}

    op = lcp.ErrorCorrect(1).on(cirq.GridQubit(0, 0))
    cost = lattice_architecture.moment_cost(op)
    assert cost == {}

    with pytest.raises(ValueError, match="Gate not recognized"):
        _ = lattice_architecture.gate_cost(cirq.Rx(rads=7).on(cirq.GridQubit(0, 0)))


def test_timing(lattice_architecture: sc_fixed_architecture.DefaultLattice) -> None:
    # This test should break first when we introduce real gate times
    gates_with_time = [
        (cirq.PhasedXZGate, 5.0),
        (cirq.CZ, 0.27),
        (cirq.MeasurementGate, 1000.0),
        (cirq.I, 0.0),
        (cirq.ResetChannel, 400.0),
    ]
    for gate, time in gates_with_time:
        if gate in lattice_architecture.phys_gate_times:
            assert lattice_architecture.phys_gate_times.get(gate) == time

    # Confirm expected errors
    with pytest.raises(ValueError, match="Gate not recognized"):
        lattice_architecture.op_time(cirq.CNOT.on(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)))


def test_string_representations() -> None:
    dsnm = sc_fixed_architecture.DefaultLattice(
        idling=True,
        post_op_correction=True,
        d=9,
        cultivation_repetition=10,
        syndrome_rounds=9,
    )
    assert str(dsnm) == "DualSpeciesNoMovement(d=9, cr=10, fd=3, sr=9)"

    sc = sc_fixed_architecture.Superconductor(
        idling=True,
        post_op_correction=True,
        d=13,
        cultivation_repetition=99,
        cultivation_fault_distance=3,
        syndrome_rounds=14,
    )
    assert str(sc) == "Superconductor(d=13, cr=99, fd=3, sr=14)"

    dsnm = sc_fixed_architecture.DefaultLattice()
    assert str(dsnm) == "DualSpeciesNoMovement(d=7, cr=1, fd=3)"


def test_distillation_cases(lattice_architecture: sc_fixed_architecture.DefaultLattice) -> None:
    # Confirm that distil is only available to movement archs
    with pytest.raises(NotImplementedError, match="movement architectures only"):
        _ = lattice_architecture._distil_cost(
            resource="T", layout=lyt.MovementDistillery(input_circuit=dst.distil_15_to_1())
        )
