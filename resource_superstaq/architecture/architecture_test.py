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
from collections.abc import Callable
from math import ceil, isclose, pi

import cirq
import cirq_superstaq as css
import numpy as np
import pytest
import qldpc

import resource_superstaq.architecture as arch
import resource_superstaq.ftqc.codepatch as codepatch
import resource_superstaq.ftqc.layout as lyt
import resource_superstaq.ftqc.logical_code_primitives as lcp
from resource_superstaq.ftqc.distil import ccz_8_to_1, distil_15_to_1
from resource_superstaq.ftqc.stim_functions import cultivate
from resource_superstaq.typing import GateCounts, _require_gate_operation




def test_architecture_exceptions() -> None:

    class FakeArch(arch.Architecture):
        def __init__(self, code: qldpc.codes.CSSCode) -> None:
            super().__init__(code=code)

        @property
        def __name__(self) -> str:
            return "FakeArch"

    # Test successful instantiation
    good_arch = FakeArch(code=qldpc.codes.SteaneCode())
    assert good_arch.d == 3
    assert good_arch.__name__ == "FakeArch"
    assert str(good_arch) == "FakeArch(d=3)"

    # Test unsuccessful instantiation
    c6_code = qldpc.codes.C6Code()
    with pytest.raises(ValueError, match="Unable to determine"):
        _ = FakeArch(c6_code)

    with pytest.raises(NotImplementedError):
        _ = good_arch.rounds
    with pytest.raises(NotImplementedError):
        _ = good_arch._cultivate_t_cost
    with pytest.raises(NotImplementedError):
        _ = good_arch._h_cost
    with pytest.raises(NotImplementedError):
        _ = good_arch._measure_cost
    with pytest.raises(NotImplementedError):
        _ = good_arch.syndrome_extract_cost(cirq.I(cirq.GridQubit(0, 0)))




def _legacy_surface_syndrome_cost(
    d: int, rounds: int, num_logical_qubits: int
) -> dict[str, GateCounts]:
    patch = lcp.RotatedCodePatch(d)
    gate_cost: GateCounts = {
        cirq.CZ: (patch.total_x_syndrome_cnots() + patch.total_z_syndrome_cnots())
        * num_logical_qubits
        * rounds,
        cirq.MeasurementGate: patch.num_measure_qubits * num_logical_qubits * rounds,
        cirq.PhasedXZGate: (
            10 * patch.num_x_stabs(full=True)
            + 2 * patch.num_z_stabs(full=True)
            + 6 * patch.num_x_stabs(full=False)
            + 2 * patch.num_z_stabs(full=False)
        )
        * num_logical_qubits
        * rounds,
        cirq.ResetChannel: patch.num_measure_qubits * num_logical_qubits * rounds,
    }
    moment_cost: GateCounts = {
        cirq.CZ: 4 * rounds,
        cirq.PhasedXZGate: 2 * rounds,
        cirq.MeasurementGate: rounds,
        cirq.ResetChannel: rounds,
    }
    return {"gate_cost": gate_cost, "moment_cost": moment_cost}


@pytest.mark.parametrize(
    ("architecture_type", "movement_moments_per_round"),
    [
        (arch.DefaultLattice, 0),
        (arch.DefaultMovement, 10),
        (arch.DualSpeciesMovement, 0),
        (arch.MeasureZonesOnly, 2),
        (arch.Superconductor, 0),
    ],
)
def test_architecture_syndrome_counts_match_legacy(
    architecture_type: Callable[..., arch.Architecture],
    movement_moments_per_round: int,
) -> None:
    d = 5
    rounds = 2
    num_logical_qubits = 2
    architecture = architecture_type(d=d, syndrome_rounds=rounds)
    qubits = cirq.LineQubit.range(num_logical_qubits)
    operation = lcp.SyndromeExtract(num_logical_qubits, rounds).on(*qubits)
    expected = _legacy_surface_syndrome_cost(d, rounds, num_logical_qubits)

    if movement_moments_per_round:
        movements = movement_moments_per_round * rounds
        expected["gate_cost"][css.MovementGate] = movements
        expected["moment_cost"][css.MovementGate] = movements

    assert architecture.gate_cost(operation) == expected["gate_cost"]
    assert architecture.moment_cost(operation) == expected["moment_cost"]


