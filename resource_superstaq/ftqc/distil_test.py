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
from math import pi

import cirq
import pytest


from resource_superstaq.ftqc.architecture import DefaultMovement
from resource_superstaq.ftqc.distil import distil_15_to_1, precompute_distil_cost
from resource_superstaq.ftqc.layout import MovementDistillery
from resource_superstaq.ftqc.logical_code_primitives import Cultivate


def test_15_to_one() -> None:
    """Check to confirm that the compression technique agrees with the standard circuit"""
    circuit = distil_15_to_1()

    # There should be exactly 15 Cultivations
    assert sum(op in cirq.GateFamily(Cultivate(pi / 4)) for op in circuit.all_operations()) == 15

    # There should be 30 Measurements
    assert sum(op in cirq.GateFamily(cirq.MeasurementGate) for op in circuit.all_operations()) == 30

    # There should be 7*5 + 15 = 50 CNOT gates
    assert sum(op in cirq.GateFamily(cirq.CNOT) for op in circuit.all_operations()) == 50

    # Every injection CNOT has correct control and target
    # There should be 15 injections CNOT gates
    # Control is data, target is ancilla
    ancilla = [op.qubits[0] for op in circuit.all_operations() if isinstance(op.gate, Cultivate)]
    num_injects = 0
    for op in circuit.all_operations():
        if op.gate == cirq.CNOT:
            control, target = op.qubits[0], op.qubits[1]
            if control in ancilla or target in ancilla:
                num_injects += 1
                assert control not in ancilla
                assert target in ancilla

    assert num_injects == 15

def test_precompute_distil_cost() -> None:
    empty_circuit = cirq.Circuit(cirq.I.on_each(*cirq.LineQubit.range(4)))
    layout = MovementDistillery(
        input_circuit=empty_circuit,
        num_t_factories=1,
        num_ccz_factories=1,
        architecture="SSM",
    )
    arc = DefaultMovement()
    with pytest.raises(ValueError, match="Unknown distillation resource"):
        _ = precompute_distil_cost("Toffoli", layout=layout, arc=arc)  # type: ignore[arg-type]

    # Distil T and CCZ have the same critical path, but T cultivation moves further, so it should be more expensive
    # Cultivation is a subcomponent, so it should be faster than the Distillation implementations
    cult = arc._cultivate_t_cost.op_time
    t_distil = precompute_distil_cost("T", layout=layout, arc=arc).op_time
    ccz_distil = precompute_distil_cost("CCZ", layout=layout, arc=arc).op_time
    assert cult < ccz_distil < t_distil
