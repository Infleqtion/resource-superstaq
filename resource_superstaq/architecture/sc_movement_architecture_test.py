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
import cirq_superstaq as css
import pytest

import resource_superstaq.ftqc.codepatch as cpa
import resource_superstaq.ftqc.distil as dst
import resource_superstaq.ftqc.layout as lyt
import resource_superstaq.ftqc.logical_code_primitives as lcp
import resource_superstaq.ftqc.stim_functions as stf
import resource_superstaq.typing as rst

from . import architecture, sc_movement_architecture


@pytest.fixture
def movement_architecture() -> sc_movement_architecture.DefaultMovement:
    return sc_movement_architecture.DefaultMovement()


class DummySurfaceArchitecture(architecture.SurfaceArchitecture):
    __name__ = "DummySurfaceArchitecture"


def test_architecture_exceptions(
    movement_architecture: sc_movement_architecture.DefaultMovement,
) -> None:
    with pytest.raises(TypeError, match="instances of cirq.GridQubit"):
        bad_move = rst._require_gate_operation(
            css.MovementGate({0: 1}).on(*cirq.LineQubit.range(2))
        )
        _ = movement_architecture.move_cost(
            bad_move, layout=lyt.MovementLayout(input_circuit=cirq.Circuit())
        )


def test_architecture_uses_surface_code_patch(
    movement_architecture: sc_movement_architecture.DefaultMovement,
) -> None:
    assert isinstance(movement_architecture.patch, cpa.RotatedSurfaceCodePatch)
    assert movement_architecture.patch.code_params == (49, 1, 7)
    assert len(movement_architecture.patch.logical_qubits) == 1


def test_illegal_gate(movement_architecture: sc_movement_architecture.DefaultMovement) -> None:
    illegal_gate = cirq.Rx(rads=2).on(cirq.LineQubit(0))
    with pytest.raises(ValueError, match="Gate not recognized"):
        _ = movement_architecture.gate_cost(illegal_gate)


@pytest.mark.parametrize("d", (3, 5, 7))
def test_movement_gate_costs(d: int) -> None:
    # Check that all gate costs are correct for movment architectures
    arc = sc_movement_architecture.DefaultMovement(d=d)
    qubit_a, qubit_b = cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)

    # Check Cultivate

    op = lcp.Cultivate(math.pi / 4).on(qubit_a)
    if d < 7:
        with pytest.warns(UserWarning, match="Returning result for d=7"):
            cost = arc.gate_cost(op)
            base_cost = stf.cultivate(dsurface=d, fault_distance=3)
    else:
        cost = arc.gate_cost(op)
        base_cost = stf.cultivate(dsurface=d, fault_distance=3)
    expected_cost = base_cost.serial
    # To account for movement we add the MovementGate to the base cost
    expected_cost[css.MovementGate] = 2 * (
        base_cost.parallel.get(cirq.CZ, 0) + base_cost.parallel.get(cirq.MeasurementGate, 0)
    )
    assert expected_cost == cost

    # Check CNOT
    op = cirq.CNOT.on(qubit_a, qubit_b)
    cost = arc.gate_cost(op)
    assert cost == {
        cirq.CZ: arc.patch.num_data_qubits,
        cirq.PhasedXZGate: arc.patch.num_data_qubits
        * 2,  # Two physical Hadamards on the data qubits
    }, cost

    # Check Syndrome on single qubit
    op = lcp.SyndromeExtract(1, 1).on(qubit_a)
    cost = arc.gate_cost(op)
    phased_xz_gates = 2 * (
        arc.patch.total_x_check_weight()
        + arc.patch.num_x_stabilizers()
        + arc.patch.num_z_stabilizers()
    )
    assert cost == {
        cirq.CZ: arc.patch.total_z_check_weight() + arc.patch.total_x_check_weight(),
        css.MovementGate: 10,
        cirq.MeasurementGate: arc.patch.num_measure_qubits,
        cirq.ResetChannel: arc.patch.num_measure_qubits,
        cirq.PhasedXZGate: phased_xz_gates,
    }

    # Check Syndrome on two qubits
    op = lcp.SyndromeExtract(2, 1).on(qubit_a, qubit_b)
    cost = arc.gate_cost(op)
    assert cost == {
        cirq.CZ: 2 * (arc.patch.total_z_check_weight() + arc.patch.total_x_check_weight()),
        css.MovementGate: 10,
        cirq.MeasurementGate: arc.patch.num_measure_qubits * 2,
        cirq.ResetChannel: arc.patch.num_measure_qubits * 2,
        cirq.PhasedXZGate: 2 * phased_xz_gates,
    }

    # Check S gate
    op = cirq.S.on(qubit_a)
    cost = arc.gate_cost(op)
    expected_cost = collections.Counter(arc.gate_cost(lcp.SyndromeExtract(1, 1).on(qubit_a)))
    expected_cost += collections.Counter(
        {cirq.CZ: (d - 1) ** 2, cirq.PhasedXZGate: d, css.MovementGate: 2}
    )
    assert cost == expected_cost

    # Check simple gates
    ops_with_expectations = [
        (cirq.I.on(qubit_a), {}),
        (cirq.Z.on(qubit_a), {}),
        (cirq.X.on(qubit_a), {}),
        (
            cirq.MeasurementGate(1).on(qubit_a),
            {
                cirq.MeasurementGate: arc.patch.num_data_qubits,
            },
        ),
        (
            cirq.H.on(qubit_a),
            {
                cirq.PhasedXZGate: arc.patch.num_data_qubits,
                css.MovementGate: 1,
            },
        ),
    ]
    for op, expectation in ops_with_expectations:
        cost = arc.gate_cost(op)
        assert cost == expectation


def test_self_returns(movement_architecture: sc_movement_architecture.DefaultMovement) -> None:
    # TODO: There are no self-returns anymore so this function is not well named
    qubit_a, qubit_b = cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)
    ops_and_expectations = [
        (cirq.ResetChannel().on(qubit_a), {cirq.ResetChannel: 97}),
        (lcp.ErrorCorrect(1).on(qubit_a), {}),
        (lcp.ErrorCorrect(2).on(qubit_a, qubit_b), {}),
    ]
    for op, expectation in ops_and_expectations:
        cost = movement_architecture.gate_cost(op)
        assert expectation == cost


def test_movement_moment_costs(
    movement_architecture: sc_movement_architecture.DefaultMovement,
) -> None:
    # Test that all primitives have moment costs
    # Where applicable, confirm that the moment cost is exact

    # Check S Gate
    op = cirq.S.on(cirq.GridQubit(0, 0))
    cost = movement_architecture.moment_cost(op)
    assert cost == {
        cirq.MeasurementGate: 1,
        cirq.CZ: 5,
        cirq.PhasedXZGate: 3,
        css.MovementGate: 12,
        cirq.ResetChannel: 1,
    }

    # Check Sydrome Extraction
    op = lcp.SyndromeExtract(1, rounds=1).on(cirq.GridQubit(0, 0))
    cost = movement_architecture.moment_cost(op)
    assert cost == {
        cirq.MeasurementGate: 1,
        cirq.CZ: 4,
        cirq.PhasedXZGate: 2,
        css.MovementGate: 10,
        cirq.ResetChannel: 1,
    }

    # Check CNOT
    op = cirq.CNOT.on(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    cost = movement_architecture.moment_cost(op)
    assert cost == {
        cirq.CZ: 1,
        cirq.PhasedXZGate: 2,
    }

    # Check H Gate
    op = cirq.H.on(cirq.GridQubit(0, 0))
    cost = movement_architecture.moment_cost(op)
    assert cost == {cirq.PhasedXZGate: 1, css.MovementGate: 1}

    op = cirq.X.on(cirq.GridQubit(0, 0))
    cost = movement_architecture.moment_cost(op)
    assert cost == {}

    op = cirq.Z.on(cirq.GridQubit(0, 0))
    cost = movement_architecture.moment_cost(op)
    assert cost == {}

    op = cirq.ResetChannel().on(cirq.GridQubit(0, 0))
    cost = movement_architecture.moment_cost(op)
    assert cost == {cirq.ResetChannel: 1}

    op = cirq.MeasurementGate(1).on(cirq.GridQubit(0, 0))
    cost = movement_architecture.moment_cost(op)
    assert cost == {cirq.MeasurementGate: 1}

    op = cirq.I.on(cirq.GridQubit(0, 0))
    cost = movement_architecture.moment_cost(op)
    assert cost == {}

    op = lcp.ErrorCorrect(1).on(cirq.GridQubit(0, 0))
    cost = movement_architecture.moment_cost(op)
    assert cost == {}

    op = cirq.Rx(rads=7).on(cirq.GridQubit(0, 0))
    with pytest.raises(ValueError, match="Gate not recognized"):
        _ = movement_architecture.moment_cost(op)


def test_timing(movement_architecture: sc_movement_architecture.DefaultMovement) -> None:
    # This test should break first when we introduce real gate times
    gates_with_time = [
        (cirq.PhasedXZGate, 5.0),
        (cirq.CZ, 0.27),
        (cirq.MeasurementGate, 1000.0),
        (cirq.I, 0.0),
        (css.MovementGate, 500.0),
        (cirq.ResetChannel, 400.0),
    ]
    for gate, time in gates_with_time:
        if gate in movement_architecture.phys_gate_times:
            assert movement_architecture.phys_gate_times.get(gate) == time

    # Confirm expected errors
    with pytest.raises(ValueError, match="Gate not recognized"):
        movement_architecture.op_time(lcp.Merge(2).on(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)))


def test_dual_species_with_movement() -> None:
    # HM never pays for Measurement
    # HM often pays to move for CZ
    # - Transversal CNOT
    # - Fold transversal S
    # - Folded Cultivation
    # The exception is Gidney Cultivation
    # This has all nearest-neighbor CZs, so no moves
    d = 7
    hm = sc_movement_architecture.DualSpeciesMovement(
        d=d,
        syndrome_rounds=1,
        cultivation_repetition=1,
        idling=False,
        post_op_correction=True,
    )
    mv = sc_movement_architecture.DefaultMovement(
        d=d,
        syndrome_rounds=1,
        cultivation_repetition=1,
        idling=False,
        post_op_correction=True,
    )

    ls = DummySurfaceArchitecture(
        d=d,
        syndrome_rounds=1,
        cultivation_repetition=1,
        idling=False,
        post_op_correction=True,
        movement=False,
    )

    assert hm._cultivate_t_cost.op_time < mv._cultivate_t_cost.op_time
    assert hm._cnot_cost == mv._cnot_cost
    assert hm._measure_cost == ls._measure_cost
    op = lcp.SyndromeExtract(1, rounds=1).on(cirq.GridQubit(0, 0))
    assert hm.syndrome_extract_cost(op).moment_cost == ls.syndrome_extract_cost(op).moment_cost
    assert hm.syndrome_extract_cost(op).gate_cost == ls.syndrome_extract_cost(op).gate_cost

    hm_folded = sc_movement_architecture.DualSpeciesMovement(
        d=d,
        cultivation_repetition=1,
        idling=False,
        post_op_correction=True,
        fold_cultiv=True,
    )
    mv_folded = sc_movement_architecture.DefaultMovement(
        d=d,
        cultivation_repetition=1,
        idling=False,
        post_op_correction=True,
        fold_cultiv=True,
    )
    assert hm_folded._cnot_cost == mv_folded._cnot_cost
    assert hm_folded._measure_cost == ls._measure_cost

    # Check that partial penalty is consistent with expection of paying one move per CZ
    folded_with_full_penalty = mv_folded._cultivate_t_cost.moment_cost
    folded_with_partial_penalty = hm_folded._cultivate_t_cost.moment_cost
    assert folded_with_partial_penalty[css.MovementGate] == folded_with_full_penalty[cirq.CZ]
    # Check that the rest of the moments are the same
    del folded_with_full_penalty[css.MovementGate]
    del folded_with_partial_penalty[css.MovementGate]
    assert folded_with_partial_penalty == folded_with_full_penalty


@pytest.mark.parametrize("fold", (True, False))
def test_mzo(fold: bool) -> None:
    # MZO always pays two Moves per measure
    # - Syndrome Extract
    # - Cultiving (folded or unfolded)
    # MZO normally does not pay the cost to move for CZ
    # The exception is folded cultivation, where it pays 1 Move per CZ
    # Transversal CNOT costs the same for MZO, SSM, and DSM

    mzo = sc_movement_architecture.MeasureZonesOnly(d=7, fold_cultiv=fold)
    ssm = sc_movement_architecture.DefaultMovement(d=7, fold_cultiv=fold)
    dsnm = DummySurfaceArchitecture(
        d=7, syndrome_rounds=1, idling=False, post_op_correction=False, movement=False
    )

    # Part 1: Syndrome Extraction
    se_op = lcp.SyndromeExtract(num_qubits=1, rounds=1).on(cirq.GridQubit(0, 0))
    mzo_se = mzo.syndrome_extract_cost(se_op).moment_cost
    ssm_se = ssm.syndrome_extract_cost(se_op).moment_cost
    dsnm_se = dsnm.syndrome_extract_cost(se_op).moment_cost

    # First check that moves are correct two times over
    mzo_se_moves = mzo_se[css.MovementGate]
    ssm_se_moves = ssm_se[css.MovementGate]
    dsnm_se_measures = dsnm_se[cirq.MeasurementGate]
    move_diff = ssm_se_moves - mzo_se_moves
    # Confirm that the difference is explained by the lack of CZ penalties
    assert move_diff == 2 * ssm_se[cirq.CZ]
    # Confirm that the difference is all attributable to Measurement penalties
    assert mzo_se_moves == 2 * dsnm_se_measures

    # As an extra check confirm that all other values are the same
    del mzo_se[css.MovementGate]
    del ssm_se[css.MovementGate]
    assert mzo_se == ssm_se
    assert mzo_se == dsnm_se

    # Part 2: Transversal CNOT
    assert mzo._cnot_cost == ssm._cnot_cost

    # Part 3: T state cultivation
    mzo_t_cult = mzo._cultivate_t_cost.moment_cost
    ssm_t_cult = ssm._cultivate_t_cost.moment_cost

    mzo_cult_moves = mzo_t_cult[css.MovementGate]
    ssm_cult_moves = ssm_t_cult[css.MovementGate]
    move_diff = ssm_cult_moves - mzo_cult_moves
    cz_movement_penalty = 1 if fold else 0

    # Confirm that movements are attributable to the CZ movement penalty
    assert move_diff == (2 - cz_movement_penalty) * ssm_t_cult[cirq.CZ]

    del mzo_t_cult[css.MovementGate]
    del ssm_t_cult[css.MovementGate]
    assert mzo_t_cult == ssm_t_cult


def test_string_representations() -> None:
    ssm = sc_movement_architecture.DefaultMovement(
        idling=True,
        post_op_correction=True,
        d=9,
        cultivation_repetition=10,
        syndrome_rounds=1,
    )
    assert str(ssm) == "SingleSpeciesMovement(d=9, cr=10, fd=3, sr=1, fold=False)"

    dsm = sc_movement_architecture.DualSpeciesMovement(
        idling=True,
        post_op_correction=True,
        d=11,
        cultivation_repetition=17,
        syndrome_rounds=1,
    )
    assert str(dsm) == "DualSpeciesMovement(d=11, cr=17, fd=3, sr=1, fold=False)"

    mzo = sc_movement_architecture.MeasureZonesOnly(
        idling=True,
        post_op_correction=True,
        d=19,
        cultivation_repetition=7,
        syndrome_rounds=5,
    )
    assert str(mzo) == "ReadoutZonesOnly(d=19, cr=7, fd=3, sr=5, fold=False)"

    ssm_fold = sc_movement_architecture.DefaultMovement(fold_cultiv=True)
    assert str(ssm_fold) == "SingleSpeciesMovement(d=7, cr=1, fd=3, sr=1, fold=True)"


def test_folded_architecture() -> None:
    folded_movement = sc_movement_architecture.DefaultMovement(fold_cultiv=True)
    normal_movement = sc_movement_architecture.DefaultMovement(fold_cultiv=False)

    folded_cultivation_time = folded_movement._cultivate_t_cost.op_time
    normal_cultivation_time = normal_movement._cultivate_t_cost.op_time

    assert folded_cultivation_time < normal_cultivation_time


def test_logical_moves(
    movement_architecture: sc_movement_architecture.DefaultMovement,
) -> None:  # TODO: Needs to be updated to work with CostDict
    # Needs to test that logical movement gates have resources and that those resources make sense
    circuit = cirq.Circuit(cirq.H.on_each(cirq.LineQubit.range(6)))
    dsm_layout = lyt.MovementLayout(
        input_circuit=circuit,
        num_t_factories=0,
        num_ccz_factories=0,
        architecture="DSM",
    )
    ssm_layout = lyt.MovementLayout(
        input_circuit=circuit,
        num_t_factories=0,
        num_ccz_factories=0,
        architecture="SSM",
    )
    interaction_move = css.MovementGate({0: 1}).on(cirq.GridQubit(0, 1), cirq.GridQubit(-1, 2))
    interaction_move = rst._require_gate_operation(interaction_move)

    # Parameters consistend for all considered moves
    dx, dy, patch_length, site_spacing = 1, 1, 14, 4
    # Parameters for inplace only
    scratch_dx, scratch_dy = 1, 2

    # Test MovementGate involving interaction zone qubit yields precompiled interaction zone cost
    expected_result = sc_movement_architecture._interaction_zone_move_precompiled(
        dx=dx, dy=dy, patch_length=patch_length, site_spacing=site_spacing
    ).op_time
    returned_result = movement_architecture.move_cost(interaction_move, layout=ssm_layout).op_time
    assert math.isclose(expected_result, returned_result)

    # Test MovementGate involving measurement zone qubit yields precompiled measurement zone cost
    measurement_move = css.MovementGate({0: 1}).on(cirq.GridQubit(1, 1), cirq.GridQubit(2, 2))
    measurement_move = rst._require_gate_operation(measurement_move)
    expected_result = sc_movement_architecture._measurement_zone_move_precompiled(
        dx=dx, dy=dy, patch_length=patch_length, site_spacing=site_spacing
    ).op_time
    returned_result = movement_architecture.move_cost(measurement_move, layout=ssm_layout).op_time
    assert math.isclose(expected_result, returned_result)

    # Test MovementGate on logical qubits yields precompiled inplace cost
    inplace_move = css.MovementGate({0: 1}).on(cirq.GridQubit(0, 0), cirq.GridQubit(1, 1))
    inplace_move = rst._require_gate_operation(inplace_move)
    expected_result = sc_movement_architecture._inplace_entanglement_move_precompiled(
        dx=dx,
        dy=dy,
        patch_length=patch_length,
        site_spacing=site_spacing,
        scratch_dx=scratch_dx,
        scratch_dy=scratch_dy,
    ).op_time
    returned_result = movement_architecture.move_cost(inplace_move, layout=dsm_layout).op_time
    assert math.isclose(expected_result, returned_result)


def test_physical_move_time() -> None:
    #  Test moving 55μm takes 200 μs in agreement with https://arxiv.org/pdf/2505.15907 when there is no startup penalty
    expected_microseconds = 200
    returned_microseconds = sc_movement_architecture._physical_move_time(55, a=5500, base_cost=0)
    assert math.isclose(expected_microseconds, returned_microseconds)

    # Test that base cost is additive
    no_startup = sc_movement_architecture._physical_move_time(l=100, a=5500, base_cost=0)
    yes_startup = sc_movement_architecture._physical_move_time(l=100, a=5500, base_cost=100)
    difference = yes_startup - no_startup
    assert math.isclose(difference, 100)

    # Test scaling goes as sqrt when there is no startup penalty
    t100 = sc_movement_architecture._physical_move_time(l=100, base_cost=0)
    t400 = sc_movement_architecture._physical_move_time(l=400, base_cost=0)
    factor = t400 / t100
    assert math.isclose(factor, 2)

    # Confirm that invalid values raise ValueError
    with pytest.raises(ValueError, match="must be non-negative"):
        _ = sc_movement_architecture._physical_move_time(l=-10)
    with pytest.raises(ValueError, match="must be positive"):
        _ = sc_movement_architecture._physical_move_time(l=1, a=-10)


def test_precompiled_moves() -> None:
    # Test measurement zone movement
    measure_zone_cost = sc_movement_architecture._measurement_zone_move_precompiled(
        dx=2, dy=2, patch_length=5, site_spacing=3
    )
    assert measure_zone_cost.gate_cost == measure_zone_cost.moment_cost == {css.MovementGate: 2}
    expected_measure_time = sc_movement_architecture._physical_move_time(
        1 * 3
    ) + 2 * sc_movement_architecture._physical_move_time(2 * 5 * 3)
    assert math.isclose(measure_zone_cost.op_time, expected_measure_time)

    # Test interaction zone movement
    interaction_zone_cost = sc_movement_architecture._interaction_zone_move_precompiled(
        dx=2, dy=2, patch_length=5, site_spacing=3
    )
    assert (
        interaction_zone_cost.gate_cost
        == interaction_zone_cost.moment_cost
        == {css.MovementGate: 3}
    )
    expected_interaction_time = (
        sc_movement_architecture._physical_move_time(1 * 3)
        + 2 * sc_movement_architecture._physical_move_time(2 * 5 * 3)
        + sc_movement_architecture._physical_move_time(0.25 * 3)
    )
    assert math.isclose(expected_interaction_time, interaction_zone_cost.op_time)

    # Test inplace movement
    inplace_cost = sc_movement_architecture._inplace_entanglement_move_precompiled(
        dx=2, dy=2, patch_length=5, site_spacing=3, scratch_dx=4, scratch_dy=4
    )
    assert inplace_cost.gate_cost == inplace_cost.moment_cost == {css.MovementGate: 3}
    expected_inplace_time = (
        sc_movement_architecture._physical_move_time(1 * 3)
        + 2 * sc_movement_architecture._physical_move_time(2 * 5 * 3)
        + 2 * sc_movement_architecture._physical_move_time(4 * 5 * 3)
    )
    assert math.isclose(expected_inplace_time, inplace_cost.op_time)


def test_y_cult_on_movement() -> None:
    ssm = sc_movement_architecture.DefaultMovement(d=11)
    mzo = sc_movement_architecture.MeasureZonesOnly(d=11)
    dsm = sc_movement_architecture.DualSpeciesMovement(d=11)
    op = rst._require_gate_operation(lcp.Cultivate(math.pi / 2).on(cirq.GridQubit(0, 0)))
    cost1 = ssm.cultivate_cost(op)
    cost2 = mzo.cultivate_cost(op)
    cost3 = dsm.cultivate_cost(op)
    assert cost3.op_time < cost2.op_time < cost1.op_time


def test_distillation_cases(
    movement_architecture: sc_movement_architecture.DefaultMovement,
) -> None:

    t_layout = lyt.MovementDistillery(
        input_circuit=dst.distil_15_to_1(),
        num_t_factories=1,
        num_ccz_factories=0,
        architecture="SSM",
    )
    ccz_layout = lyt.MovementDistillery(
        input_circuit=dst.ccz_8_to_1(),
        num_t_factories=0,
        num_ccz_factories=1,
        architecture="SSM",
    )
    # Confirm distil_cost raises TypeError when called on a non-Distil gate
    with pytest.raises(TypeError, match="Operation is not an instance of Distil"):
        _ = movement_architecture.distil_cost(op=cirq.X.on(cirq.GridQubit(0, 0)), layout=t_layout)
    # Confirm distil_cost raises TypeError when provided wrong layout
    with pytest.raises(TypeError, match="layout must be a MovementDistillery"):
        _ = movement_architecture.distil_cost(
            op=lcp.Distil("T").on(*cirq.LineQubit.range(31)),  # type: ignore[arg-type]
            layout=lyt.MovementLayout(input_circuit=dst.distil_15_to_1()),  # type: ignore[arg-type]
        )
    # Confirm _distil_cost raises ValueError when given invalid resource
    with pytest.raises(ValueError, match="Unknown distillation resource"):
        _ = movement_architecture._distil_cost(resource="Toffoli", layout=ccz_layout)  # type: ignore[arg-type]
    assert lcp.Distil in movement_architecture.op_cost

    # Make sure that distillation repetition parameter behaves as expected
    distil_once = sc_movement_architecture.DefaultMovement(distillation_repetition=1)
    distil_thrice = sc_movement_architecture.DefaultMovement(distillation_repetition=3)
    t_once = distil_once._distil_cost("T", layout=t_layout).op_time
    ccz_once = distil_once._distil_cost("CCZ", layout=ccz_layout).op_time
    t_thrice = distil_thrice._distil_cost("T", layout=t_layout).op_time
    ccz_thrice = distil_thrice._distil_cost("CCZ", layout=ccz_layout).op_time
    assert t_thrice == 3 * t_once
    assert ccz_thrice == 3 * ccz_once


def test_correction_exception(
    movement_architecture: sc_movement_architecture.DefaultMovement,
) -> None:
    with pytest.raises(TypeError, match="Operation is not an instance of ResourceCorrection"):
        _ = movement_architecture.correction_cost(cirq.X.on(cirq.GridQubit(0, 0)))
