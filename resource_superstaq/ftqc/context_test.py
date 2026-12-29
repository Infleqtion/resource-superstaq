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
import cirq
import pytest

import resource_superstaq.ftqc.context as ctx
import resource_superstaq.ftqc.layout2 as lyt


def simplified_movement_layout(
    program_qubits: int,
    t_cultivation_factories: int,
    t_distillation_factories: int,
    ccz_distillation_factories: int,
) -> lyt.Layout:
    return lyt.generate_movement_layout(
        surface_code_program_qubits=program_qubits,
        surface_code_distance=3,
        t_cultivation_factories=t_cultivation_factories,
        t_distillation_factories=t_distillation_factories,
        ccz_distillation_factories=ccz_distillation_factories,
        interaction_zone=False,
        measure_zone=False,
    )


def test_bare_movement_context() -> None:
    circuit = cirq.Circuit(cirq.I.on_each(cirq.LineQubit.range(3)))
    layout = simplified_movement_layout(3, 0, 0, 0)
    context = ctx.build_movement_context(circuit, layout)
    expected_roles = {
        0: ctx.PatchRoles.PROGRAM,
        1: ctx.PatchRoles.PROGRAM,
        2: ctx.PatchRoles.PROGRAM,
    }

    assert context.roles == expected_roles
    assert set(context.qid_to_pid) == set(cirq.LineQubit.range(3))
    assert set(context.qid_to_pid.values()) == {0, 1, 2}
    assert context.pid_to_qid == {pid: qid for qid, pid in context.qid_to_pid.items()}
    assert context.factories == {}
    assert context.blocks == {}
    assert not context.distil_t
    assert context.cult_t
    assert not context.dynamic
    assert context.transversal_cnot
    assert context.num_ccz_factories == 0
    assert context.num_t_factories == 0
    assert not context.num_s_factories
    assert context.post_op_syndrome_extraction
    assert not context.idling

    # Test that removing a patch raises an error
    layout.remove(1)
    with pytest.raises(ValueError, match="does not equal patches expected"):
        _ = ctx.build_movement_context(circuit, layout)


@pytest.mark.parametrize(
    "t_cults, t_dists, ccz_dists",
    [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 0),  # Should raise an error
    ],
)
def test_movement_context_with_factories(t_cults: int, t_dists: int, ccz_dists: int) -> None:
    circuit = cirq.Circuit(cirq.I.on_each(cirq.LineQubit.range(3)))
    layout = simplified_movement_layout(3, t_cults, t_dists, ccz_dists)
    if t_cults and t_dists:
        with pytest.raises(
            ValueError, match="Current compilation does not support two types of T generation"
        ):
            _ = ctx.build_movement_context(
                circuit,
                layout,
                t_cultivation_factories=t_cults,
                t_distillation_factories=t_dists,
                ccz_distillation_factories=ccz_dists,
            )
        return
    context = ctx.build_movement_context(
        circuit,
        layout,
        t_cultivation_factories=t_cults,
        t_distillation_factories=t_dists,
        ccz_distillation_factories=ccz_dists,
    )
    assert sum(role == ctx.PatchRoles.PROGRAM for role in context.roles.values()) == 3
    assert (
        sum(role == ctx.PatchRoles.T_FACTORY for role in context.roles.values())
        == t_cults + 31 * t_dists
    )
    assert (
        sum(role == ctx.PatchRoles.CCZ_FACTORY for role in context.roles.values()) == 23 * ccz_dists
    )

    assert context.distil_t == bool(t_dists)
    assert context.cult_t != bool(t_dists)
    assert context.num_t_factories == t_cults + t_dists
    assert context.num_ccz_factories == ccz_dists


def test_column_context() -> None:
    circuit = cirq.Circuit(cirq.I.on_each(cirq.LineQubit.range(3)))
    layout = lyt.generate_column_layout(3, 3)
    context = ctx.build_column_context(circuit, layout, 3)
    expected_roles = {
        0: ctx.PatchRoles.S_FACTORY,
        1: ctx.PatchRoles.ANCILLA,
        2: ctx.PatchRoles.PROGRAM,
        3: ctx.PatchRoles.ANCILLA,
        4: ctx.PatchRoles.PROGRAM,
        5: ctx.PatchRoles.ANCILLA,
        6: ctx.PatchRoles.S_FACTORY,  # SAQAQAS
        7: ctx.PatchRoles.T_FACTORY,
        8: ctx.PatchRoles.ANCILLA,
        9: ctx.PatchRoles.ANCILLA,
        10: ctx.PatchRoles.ANCILLA,
        11: ctx.PatchRoles.ANCILLA,
        12: ctx.PatchRoles.ANCILLA,
        13: ctx.PatchRoles.T_FACTORY,  # TAAAAAT
        14: ctx.PatchRoles.S_FACTORY,
        15: ctx.PatchRoles.ANCILLA,
        16: ctx.PatchRoles.PROGRAM,
        17: ctx.PatchRoles.ANCILLA,
        18: ctx.PatchRoles.ANCILLA,
        19: ctx.PatchRoles.ANCILLA,
        20: ctx.PatchRoles.S_FACTORY,  # SAQAAAS
        21: ctx.PatchRoles.T_FACTORY,
        22: ctx.PatchRoles.ANCILLA,
        23: ctx.PatchRoles.ANCILLA,
        24: ctx.PatchRoles.ANCILLA,
        25: ctx.PatchRoles.ANCILLA,
        26: ctx.PatchRoles.ANCILLA,
        27: ctx.PatchRoles.T_FACTORY,  # TAAAAAT
    }
    assert context.roles == expected_roles

    # Logical qubits occupy three of the four available logical slots.
    assert set(context.qid_to_pid[q] for q in cirq.LineQubit.range(3)) == {2, 4, 16}

    # The unused logical slot becomes an ancilla.
    assert context.qid_to_pid[cirq.NamedQubit("2-4-2")] == 18

    # Mappings are reversible.
    assert context.pid_to_qid == {pid: qid for qid, pid in context.qid_to_pid.items()}

    assert context.factories == {}
    assert context.blocks == {}
    assert context.num_s_factories == 8
    assert context.num_t_factories == 8
    assert context.num_ccz_factories == 0

    assert not context.distil_t
    assert context.cult_t
    assert not context.dynamic
    assert not context.transversal_cnot

    # Test that removing a patch raises an error
    layout.remove(1)
    with pytest.raises(ValueError, match="does not equal patches expected"):
        _ = ctx.build_column_context(circuit, layout, 3)
