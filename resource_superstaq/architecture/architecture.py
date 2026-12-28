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

import abc
import collections
from copy import copy
from functools import cached_property, lru_cache
from math import ceil
from random import randint
from typing import Callable, Literal

import cirq
import cirq_superstaq as css
import numpy as np
import qldpc

import resource_superstaq as rss
import resource_superstaq.ftqc.codepatch as codepatch
import resource_superstaq.ftqc.logical_code_primitives as lcp
from resource_superstaq.ftqc.distil import precompute_distil_cost
from resource_superstaq.ftqc.layout import MovementDistillery, MovementLayout
from resource_superstaq.ftqc.stim_functions import cultivate
from resource_superstaq.typing import CostDict, GateCounts, GateKey, _require_gate_operation

NEUTRAL_GATES: dict[GateKey, float] = {  # From Harvard paper (https://arxiv.org/pdf/2506.20661)
    cirq.CZ: 0.27,
    cirq.PhasedXZGate: 5.0,  # Based on single qubit gate times
    cirq.ResetChannel: 400,  # A few hundred us
    cirq.MeasurementGate: 1000,  # Best guess from 500us for atom movement during readout
    css.MovementGate: 500,
    cirq.CCZ: 0.27,
}

SUPERCOND_GATES: dict[GateKey, float] = {
    # Times are in microseconds
    cirq.PhasedXZGate: 0.020,  # 20ns Used to represent all single qubit gates
    cirq.CZ: 0.040,  # 40ns  These both come from https://web.physics.ucsb.edu/~martinisgroup/papers/Barends2014.pdf (page 5)
    cirq.ResetChannel: 1,  # Based on 1us cycle time assumed by https://arxiv.org/pdf/2505.15917 (Gidney RSA 2025)
    cirq.MeasurementGate: 0.5,  # https://arxiv.org/abs/2308.02079
}




def _syndrome_extract_cost(
    rounds: int,
    num_logical_qubits: int,
    patch: codepatch.CSSCodePatch,
) -> CostDict:
    """Calculates the cost of syndrome extraction in terms of physical gates"""
    # This is how SE should look...
    # ...for a (full) X stabilizer
    # RESET H CZ CZ CZ CZ H MEASURE  <--Measure Qubit
    #       H CZ  |  |  | H
    #       H    CZ  |  | H
    #       H       CZ  | H
    #       H          CZ H
    # ...for a (full) Z stabilizer
    # RESET H CZ CZ CZ CZ H MEASURE  <--Measure Qubit
    #         CZ  |  |  |
    #            CZ  |  |
    #               CZ  |
    #                  CZ
    x_check_weight = patch.total_x_check_weight()
    z_check_weight = patch.total_z_check_weight()
    phased_xz_gates = 2 * (x_check_weight + patch.num_x_stabilizers() + patch.num_z_stabilizers())
    gate_cost: GateCounts = {
        cirq.MeasurementGate: patch.num_measure_qubits * num_logical_qubits * rounds,
        cirq.CZ: (x_check_weight + z_check_weight) * num_logical_qubits * rounds,
        cirq.ResetChannel: patch.num_measure_qubits * num_logical_qubits * rounds,
        cirq.PhasedXZGate: phased_xz_gates * num_logical_qubits * rounds,
    }
    moment_cost: GateCounts = {
        cirq.MeasurementGate: rounds,
        cirq.ResetChannel: rounds,
        cirq.CZ: 4 * rounds,  # 4 per stabilizer type
        cirq.PhasedXZGate: 2 * rounds,  # 2 per stabilizer type
    }
    return CostDict(gate_cost=gate_cost, moment_cost=moment_cost, op_time=-1)





class Architecture(abc.ABC):
    """Class for representing device architectures.

    Generally, only subclasses of this class should be used.
    Comes preloaded with many primitive costs that are shared among the current set of subclasses.
    """

    def __init__(
        self,
        code: qldpc.codes.CSSCode,
        distance_to_use: int | None = None,
    ) -> None:
        self._code = code
        self._primitives: cirq.Gateset = cirq.Gateset()
        self._phys_gate_times: dict[GateKey, float]
        self.patch: rss.ftqc.codepatch.CodePatch

        if distance_to_use is not None:
            self.d = distance_to_use
        else:
            set_distance = code.get_distance_if_known()
            if set_distance is None:
                raise ValueError("Unable to determine a code distance for `code`.")
            self.d = int(set_distance)

        self.__post_init__()

    ### Fundamental Cost Counting Methods ###
    # These should never be overwritten
    def gate_cost(self, op: cirq.Operation, **kwargs: object) -> GateCounts:
        gate_op = _require_gate_operation(op=op)
        try:
            return self.op_cost[type(gate_op.gate)](gate_op, **kwargs).gate_cost
        except KeyError:
            raise ValueError("Gate not recognized")

    def op_time(self, op: cirq.Operation, **kwargs: object) -> float:
        gate_op = _require_gate_operation(op=op)
        try:
            return self.op_cost[type(gate_op.gate)](gate_op, **kwargs).op_time
        except KeyError:
            raise ValueError("Gate not recognized")

    def moment_cost(self, op: cirq.Operation, **kwargs: object) -> GateCounts:
        gate_op = _require_gate_operation(op=op)
        try:
            return self.op_cost[type(gate_op.gate)](gate_op, **kwargs).moment_cost
        except KeyError:
            raise ValueError("Gate not recognized")

    def total_time(self, moment_cost_dict: GateCounts) -> float:
        return sum(
            num_ops * self.phys_gate_times[phys_op] for phys_op, num_ops in moment_cost_dict.items()
        )

    ### Properties ###
    # These are particular costs that are often repeated
    # In the future, they could be the counts of a NISQ compiler on a single Primitive
    # Some are cached because they can be expensive to call repeatedly

    # Since there are many ways to generate T states, each Architecture subclass must specify their particular method
    @cached_property
    def _cultivate_t_cost(self) -> CostDict:
        raise NotImplementedError

    @property
    def rounds(self) -> int:
        raise NotImplementedError

    def _distil_cost(self, resource: Literal["T", "CCZ"], layout: MovementDistillery) -> CostDict:
        raise NotImplementedError(
            "Distillation is currently reserved to distillation movement architectures only"
        )

    @cached_property
    def _h_cost(self) -> CostDict:
        raise NotImplementedError

    @cached_property
    def _x_cost(self) -> CostDict:
        return CostDict(op_time=0, moment_cost={}, gate_cost={})

    @cached_property
    def _z_cost(self) -> CostDict:
        return CostDict(op_time=0, moment_cost={}, gate_cost={})

    @cached_property
    def _i_cost(self) -> CostDict:
        return CostDict(op_time=0, moment_cost={}, gate_cost={})

    @cached_property
    def _measure_cost(self) -> CostDict:
        raise NotImplementedError

    @property
    def phys_gate_times(self) -> dict[GateKey, float]:
        return self._phys_gate_times

    @property
    @abc.abstractmethod
    def __name__(self) -> str:  # pragma: no cover
        pass

    @property
    def primitives(self) -> cirq.Gateset:
        return self._primitives

    zone_ops: cirq.Gateset = cirq.Gateset()

    alley_ops: cirq.Gateset = cirq.Gateset()

    ### Top Level Cost Methods ###
    # Functions used to interpret the costs of Primitives in the form of cirq operations
    # The ones here are common among all architectures currently
    def syndrome_extract_cost(self, op: cirq.Operation, **kwargs: object) -> CostDict:
        raise NotImplementedError

    def error_correct_cost(self, op: cirq.GateOperation, **kwargs: object) -> CostDict:
        return CostDict(op_time=0, moment_cost={}, gate_cost={})

    def measure_cost(self, op: cirq.GateOperation, **kwargs: object) -> CostDict:
        return self._measure_cost

    def x_cost(self, op: cirq.GateOperation, **kwargs: object) -> CostDict:
        return self._x_cost

    def z_cost(self, op: cirq.GateOperation, **kwargs: object) -> CostDict:
        return self._z_cost

    def reset_channel_cost(self, op: cirq.GateOperation, **kwargs: object) -> CostDict:
        gate_cost: GateCounts = {
            type(op.gate): op.gate.num_qubits() * self.patch.num_physical_qubits
        }
        moment_cost: GateCounts = {cirq.ResetChannel: 1}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def i_cost(self, op: cirq.GateOperation, **kwargs: object) -> CostDict:
        return self._i_cost

    def h_cost(self, op: cirq.GateOperation, **kwargs: object) -> CostDict:
        return self._h_cost

    ### Extra Methods ###
    def __post_init__(self) -> None:
        # Initialize with all shared Primitives then add special ones later
        self.op_cost: dict[type[cirq.Gate], Callable[..., CostDict]] = {
            type(cirq.X): self.x_cost,
            type(cirq.Z): self.z_cost,
            type(cirq.I): self.i_cost,
            type(cirq.H): self.h_cost,
            cirq.MeasurementGate: self.measure_cost,
            cirq.ResetChannel: self.reset_channel_cost,
        }

    def __str__(self) -> str:
        name = self.__name__
        distance = self.d
        return f"{name}(d={distance})"


class SurfaceArchitecture(Architecture):
    """Class for representing device architectures.

    Generally, only subclasses of this class should be used.
    Comes preloaded with many primitive costs that are shared among the current set of subclasses.
    """

    def __init__(
        self,
        idling: bool,
        post_op_correction: bool,
        movement: bool,
        d: int = 7,
        cultivation_repetition: int = 1,
        cultivation_fault_distance: Literal[3, 5] = 3,
        syndrome_rounds: int | None = None,
        fold_cultiv: bool = False,
    ) -> None:
        self.idling: bool = idling
        self.post_op_correction: bool = post_op_correction
        self.movement: bool = movement
        self.cultivation_repetition: int = cultivation_repetition
        self.cultivation_fault_distance: Literal[3, 5] = cultivation_fault_distance
        self.fold_cultiv: bool = fold_cultiv
        self.syndrome_rounds: int | None = syndrome_rounds
        self.patch: codepatch.RotatedSurfaceCodePatch = codepatch.RotatedSurfaceCodePatch(
            patch_id=0, d=d
        )
        super().__init__(
            self.patch.qldpc_code,
            distance_to_use=d,
        )
        self.__post_init__()

    @property
    def rounds(self) -> int:
        if self.syndrome_rounds is None:
            return self.d
        return self.syndrome_rounds

    def syndrome_extract_cost(self, op: cirq.Operation, **kwargs: object) -> CostDict:
        cost_dict = _syndrome_extract_cost(
            rounds=self.rounds, num_logical_qubits=len(op.qubits), patch=self.patch
        )
        cost_dict.op_time = self.total_time(moment_cost_dict=cost_dict.moment_cost)
        return cost_dict

    @cached_property
    def _measure_cost(self) -> CostDict:
        gate_cost: GateCounts = {cirq.MeasurementGate: self.patch.num_data_qubits}
        moment_cost: GateCounts = {cirq.MeasurementGate: 1}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    @cached_property
    def _cultivate_y_cost(self) -> CostDict:
        """Cost estimate for measuring a surface code patch in the Y basis. Measuring in the Y basis facilitates gate teleportation the same way that cultivating T does.
        The procedure is based on [Inplace access to the Surface Code Y Basis](https://arxiv.org/pdf/2302.07395v2).
        The cost estimates were generated by looking carefully at circuits produced from https://doi.org/10.5281/zenodo.7487893.
        """
        single_qubit_moments = 5
        reset_moments = 1
        cz_moments = 5
        measure_moments = 1
        Y_moment_cost: collections.Counter[GateKey] = collections.Counter(
            {
                cirq.PhasedXZGate: single_qubit_moments,
                cirq.CZ: cz_moments,
                cirq.MeasurementGate: measure_moments,
                cirq.ResetChannel: reset_moments,
            },
        )
        se_moment_cost = collections.Counter(
            _syndrome_extract_cost(
                rounds=ceil(self.d / 2), num_logical_qubits=1, patch=self.patch
            ).moment_cost
        )

        # TODO: Perhaps cannonical cost includes SE before and afer for a total of two more units of SE
        moment_cost = se_moment_cost + Y_moment_cost + Y_moment_cost
        op_time = self.total_time(moment_cost_dict=moment_cost)

        # For the gate cost, let's just approximate it with one round of syndrome extraction with an additional d-1 diagonal of CZ gates
        se_gate_cost = collections.Counter(
            _syndrome_extract_cost(
                rounds=ceil(self.d / 2), num_logical_qubits=1, patch=self.patch
            ).gate_cost
        )
        Y_gate_cost = se_gate_cost.copy()
        Y_gate_cost[cirq.CZ] += self.d - 1
        gate_cost = se_gate_cost + Y_gate_cost + Y_gate_cost

        return CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def cultivate_cost(self, op: cirq.GateOperation, **kwargs: object) -> CostDict:
        assert isinstance(op.gate, lcp.Cultivate)
        theta = op.gate.theta
        if np.isclose(theta, np.pi / 2):
            return self._cultivate_y_cost
        if np.isclose(theta, np.pi / 4):
            return self._cultivate_t_cost
        raise ValueError(f"Cultivation cost is not defined for angle: {theta}")

    def __post_init__(self) -> None:
        # Initialize with all shared Primitives then add special ones later
        super().__post_init__()
        self.op_cost.update(
            {
                lcp.Cultivate: self.cultivate_cost,
                lcp.SyndromeExtract: self.syndrome_extract_cost,
                lcp.ErrorCorrect: self.error_correct_cost,
            }
        )
        self._phys_gate_times = NEUTRAL_GATES.copy()

    def __str__(self) -> str:
        name = self.__name__
        distance = self.d
        cultivation_repetition = self.cultivation_repetition
        round_str = f", sr={self.syndrome_rounds}" if self.syndrome_rounds is not None else ""
        fault_str = f", fd={self.cultivation_fault_distance}"
        fold_str = f", fold={self.fold_cultiv}" if self.movement else ""
        return f"{name}(d={distance}, cr={cultivation_repetition}{fault_str}{round_str}{fold_str})"


