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
import enum
import itertools
from dataclasses import dataclass, field

import cirq

import resource_superstaq.ftqc.codepatch as cpa
import resource_superstaq.ftqc.layout2 as lyt


class PatchRoles(enum.Enum):
    UNASSIGNED = 0
    PROGRAM = 1
    ANCILLA = 2
    S_FACTORY = 3
    T_FACTORY = 4
    CCZ_FACTORY = 5
    INTERACTION_ZONE = 6
    MEASUREMENT_ZONE = 7


@dataclass(frozen=True)
class StaticConfigs:
    """Compiler information that does not change over the course of the compilation"""

    transversal_cnot: bool = False
    distil_t: bool = False  # False implies cultivation
    dynamic: bool = False  # Flag for whether to have probabilities on the gate operations
    post_op_syndrome_extraction: bool = (
        True  # Perform syndrome extraction after transversal operations
    )
    idling: bool = False
    max_s_factories: int = 0
    max_t_factories: int = 0
    max_ccz_factories: int = 0


@dataclass
class DynamicConfigs:
    """Compiler information that can be updated over the course of compilation"""

    qid_to_pid: dict[cirq.Qid, int]  # These do get mutated when zones get added...currently
    pid_to_qid: dict[int, cirq.Qid] = field(default_factory=dict)
    roles: dict[int, PatchRoles] = field(default_factory=dict)
    factories: dict[tuple[int, ...], int] = field(default_factory=dict)  # {factory: resource type}
    blocks: dict[tuple[int, ...], tuple[int, ...]] = field(default_factory=dict)  # {factory: block}
    # def __post_init__(self):
    #     if self.qid_to_pid and not self.pid_to_qid:
    #         self.pid_to_qid = {pid: qid for qid, pid in self.qid_to_pid.items()}


@dataclass
class Context:
    """Information needed by the compiler to do its job, separated by static and dynamic components."""

    static_configs: StaticConfigs
    dynamic_configs: DynamicConfigs

    @property
    def roles(self) -> dict[int, PatchRoles]:
        return self.dynamic_configs.roles

    @property
    def qid_to_pid(self) -> dict[cirq.Qid, int]:
        return self.dynamic_configs.qid_to_pid

    @property
    def pid_to_qid(self) -> dict[int, cirq.Qid]:
        return self.dynamic_configs.pid_to_qid

    @property
    def factories(self) -> dict[tuple[int, ...], int]:
        return self.dynamic_configs.factories

    @property
    def blocks(self) -> dict[tuple[int, ...], tuple[int, ...]]:
        return self.dynamic_configs.blocks

    @property
    def transversal_cnot(self) -> bool:
        return self.static_configs.transversal_cnot

    @property
    def distil_t(self) -> bool:
        return self.static_configs.distil_t

    @property
    def cult_t(self) -> bool:
        return not self.static_configs.distil_t

    @property
    def dynamic(self) -> bool:
        return self.static_configs.dynamic

    @property
    def num_s_factories(self) -> int:
        return self.static_configs.max_s_factories

    @property
    def num_t_factories(self) -> int:
        return self.static_configs.max_t_factories

    @property
    def num_ccz_factories(self) -> int:
        return self.static_configs.max_ccz_factories

    @property
    def post_op_syndrome_extraction(self) -> bool:
        return self.static_configs.post_op_syndrome_extraction

    @property
    def idling(self) -> bool:
        return self.static_configs.idling


def build_movement_context(
    circuit: cirq.Circuit,
    layout: lyt.Layout,
    t_cultivation_factories: int = 0,
    t_distillation_factories: int = 0,
    ccz_distillation_factories: int = 0,
    dynamic: bool = False,
    *,
    post_op_syndrome_extraction: bool = True,
    idling: bool = False,
    max_s_factories: int = 0,
) -> Context:
    """
    A replacement for much of the logic that was in the various flavors of `MovementLayout` previously.
    Instead of holding information about allocated qubits and roles within the Layout class, we want to let the compiler manage this context.
    This function should represent the outcome of several choices no that context.
    It takes in a circuit and operates under the assumption that all program qubits will require surface code patches.
    It ensures that the Layout has been built with enough space to hold all of the expected patches.
    `t_cultivation_factories` is the number of factories cultivating T states (1 patch per factory)
    `t_distillation_factories` is the number of factories distilling T states (31 patches per factory)
        It includes extra space for cultivating T states within its block, like the old version
        An error is raised if both types of factories is requested
    `ccz_distillation_factories` is the number of factories distilling CCZ states (23 patches per factory)
        It also includes extra space for cultivating T states within its block, like the old version
    `dynamic` is a compiler keyword argument that should eventually become obselete
    The main role of this function is to create an initial mapping between patch ids and qids and to assign patch ids to roles before compilation begins.
    In a better world, this mapping and allocation would happen dynamically during compilation, but the first step is getting the context out of the Layout class.
    """
    if t_cultivation_factories and t_distillation_factories:
        raise ValueError("Current compilation does not support two types of T generation")
    surface_code_program_qubits = cirq.num_qubits(circuit)
    total_surface_code_patches = (
        surface_code_program_qubits  # Logical qubits required by the circuit
        + t_cultivation_factories  # Patches dedicated to T state cultivation
        + 31 * t_distillation_factories  # 15 ancilla + 15 Cult + 1 Out
        + 23 * ccz_distillation_factories  # 8 Cult + 12 Ancilla + 3 Out
    )
    patches_in_layout = len(
        [
            p
            for p in layout.placements.values()
            if isinstance(p.element, cpa.RotatedSurfaceCodePatch)
        ]
    )
    if patches_in_layout != total_surface_code_patches:
        raise ValueError(
            f"Patches in Layout ({patches_in_layout}) does not equal patches expected ({total_surface_code_patches})"
        )
    qid_to_pid: dict[cirq.Qid, int] = {}
    roles: dict[int, PatchRoles] = {}
    counter = 0
    for qid in circuit.all_qubits():
        qid_to_pid[qid] = counter
        roles[counter] = PatchRoles.PROGRAM
        counter += 1
    for idx in range(t_cultivation_factories):
        qid = cirq.NamedQubit(f"ct{idx}")
        qid_to_pid[qid] = counter
        roles[counter] = PatchRoles.T_FACTORY
        counter += 1
    for idx in range(t_distillation_factories * 31):
        qid = cirq.NamedQubit(f"dt{idx}")
        qid_to_pid[qid] = counter
        roles[counter] = PatchRoles.T_FACTORY
        counter += 1
    for idx in range(ccz_distillation_factories * 23):
        qid = cirq.NamedQubit(f"ccz{idx}")
        qid_to_pid[qid] = counter
        roles[counter] = PatchRoles.CCZ_FACTORY
        counter += 1
    pid_to_qid = {pid: qid for qid, pid in qid_to_pid.items()}
    static_configs = StaticConfigs(
        transversal_cnot=True,
        distil_t=t_distillation_factories > 0,
        max_t_factories=t_distillation_factories or t_cultivation_factories,
        max_ccz_factories=ccz_distillation_factories,
        dynamic=dynamic,
        post_op_syndrome_extraction=post_op_syndrome_extraction,
        idling=idling,
        max_s_factories=max_s_factories,
    )
    dynamic_configs = DynamicConfigs(qid_to_pid=qid_to_pid, pid_to_qid=pid_to_qid, roles=roles)
    return Context(static_configs=static_configs, dynamic_configs=dynamic_configs)


def build_column_context(
    circuit: cirq.Circuit,
    layout: lyt.Layout,
    surface_code_distance: int,
    dynamic: bool = False,
    *,
    post_op_syndrome_extraction: bool = True,
    idling: bool = False,
    max_ccz_factories: int = 0,
) -> Context:
    """
    This function largely replaces the `ColumnLayout`.
    It assigns qubit roles according to a layered procedure, where each logical qubit gets an S factory and a T factory.
    It lazily maps QIDs in `circuit` to patches in the layout.
    """
    expected_rows = cirq.num_qubits(circuit) + cirq.num_qubits(circuit) % 2
    expected_cols = 7
    patches_in_layout = len(
        [
            p
            for p in layout.placements.values()
            if isinstance(p.element, cpa.RotatedSurfaceCodePatch)
        ]
    )
    expected_patches = expected_rows * expected_cols
    if patches_in_layout != expected_patches:
        raise ValueError(
            f"Patches in Layout ({patches_in_layout}) does not equal patches expected ({expected_patches})"
        )
    expected_length = 2 * surface_code_distance - 1

    def get_patch_id_at(logical_row: int, logical_col: int) -> int:
        anchor_row, anchor_col = logical_row * expected_length, logical_col * expected_length
        match_placements = {
            obj
            for obj in layout.placements.values()
            if obj.row == anchor_row and obj.col == anchor_col
        }
        assert len(match_placements) == 1
        patch = match_placements.pop().element
        assert isinstance(patch, cpa.RotatedSurfaceCodePatch)
        return patch.patch_id

    qid_to_pid: dict[cirq.Qid, int] = {}
    roles: dict[int, PatchRoles] = {}
    role_cycle = itertools.cycle(
        [
            PatchRoles.S_FACTORY,  # SAQAQAS
            PatchRoles.ANCILLA,
            PatchRoles.PROGRAM,
            PatchRoles.ANCILLA,
            PatchRoles.PROGRAM,
            PatchRoles.ANCILLA,
            PatchRoles.S_FACTORY,
            PatchRoles.T_FACTORY,  # TAAAAAT
            PatchRoles.ANCILLA,
            PatchRoles.ANCILLA,
            PatchRoles.ANCILLA,
            PatchRoles.ANCILLA,
            PatchRoles.ANCILLA,
            PatchRoles.T_FACTORY,
        ]
    )
    qid_iter = iter(circuit.all_qubits())

    for logical_row in range(expected_rows):
        for logical_col in range(expected_cols):
            pid = get_patch_id_at(logical_row, logical_col)
            role_index = next(role_cycle)

            roles[pid] = role_index
            if role_index == PatchRoles.PROGRAM:
                try:
                    qid = next(qid_iter)
                except StopIteration:  # Overwrite non-existent logical qubit
                    qid = cirq.NamedQubit(f"{logical_row}-{logical_col}-{PatchRoles.ANCILLA.value}")
                    roles[pid] = PatchRoles.ANCILLA
            else:
                qid = cirq.NamedQubit(f"{logical_row}-{logical_col}-{role_index.value}")
            qid_to_pid[qid] = pid
    pid_to_qid = {pid: qid for qid, pid in qid_to_pid.items()}
    static_configs = StaticConfigs(
        transversal_cnot=False,
        distil_t=False,
        max_t_factories=2 * expected_rows,
        max_s_factories=2 * expected_rows,
        dynamic=dynamic,
        post_op_syndrome_extraction=post_op_syndrome_extraction,
        idling=idling,
        max_ccz_factories=max_ccz_factories,
    )
    dynamic_configs = DynamicConfigs(
        qid_to_pid=qid_to_pid,
        pid_to_qid=pid_to_qid,
        roles=roles,
    )
    return Context(static_configs=static_configs, dynamic_configs=dynamic_configs)
