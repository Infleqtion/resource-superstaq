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

import collections
import copy
import functools
import math
import typing

import cirq
import cirq_superstaq as css

import resource_superstaq.architecture as arch
import resource_superstaq.ftqc.logical_code_primitives as lcp
import resource_superstaq.ftqc.stim_functions as stf
import resource_superstaq.typing as rst


@functools.lru_cache(maxsize=128)
def _merge_cost(
    d: int,
    k: int,
    smooth: bool,
) -> rst.CostDict:
    """Calculates the resources required to implement the merge operation.
    d is the code distance, k is the number of patches being merged, and smooth indicates if patches are being joined at the Z or X boundary
    """
    assert k >= 2

    endpoints = 2
    buffers = k - 1
    intermediates = k - 2

    end_patch = lcp.EndpointPatch(d=d, smooth=smooth)
    buff_patch = lcp.BufferCodePatch(d=d, smooth=smooth)
    inter_patch = lcp.IntermediatePatch(d=d, smooth=smooth)

    full_z_stabs = (
        endpoints * end_patch.num_z_stabs(full=True)
        + buffers * buff_patch.num_z_stabs(full=True)
        + intermediates * inter_patch.num_z_stabs(full=True)
    )
    full_x_stabs = (
        endpoints * end_patch.num_x_stabs(full=True)
        + buffers * buff_patch.num_x_stabs(full=True)
        + intermediates * inter_patch.num_x_stabs(full=True)
    )

    partial_z_stabs = (
        endpoints * end_patch.num_z_stabs(full=False)
        + buffers * buff_patch.num_z_stabs(full=False)
        + intermediates * inter_patch.num_z_stabs(full=False)
    )

    partial_x_stabs = (
        endpoints * end_patch.num_x_stabs(full=False)
        + buffers * buff_patch.num_x_stabs(full=False)
        + intermediates * inter_patch.num_x_stabs(full=False)
    )

    cz_gates = d * (2 * (partial_x_stabs + partial_z_stabs) + 4 * (full_x_stabs + full_z_stabs))
    rz_gates = d * (8 * full_x_stabs + 2 * full_z_stabs + 6 * partial_x_stabs + 2 * partial_z_stabs)
    measures = d * (full_z_stabs + full_x_stabs + partial_z_stabs + partial_x_stabs)
    resets = measures

    gate_cost: rst.GateCounts = {
        cirq.CZ: cz_gates,
        cirq.PhasedXZGate: rz_gates,
        cirq.MeasurementGate: measures,
        cirq.ResetChannel: resets,
    }
    moment_cost: rst.GateCounts = {
        cirq.CZ: 4 * d,
        cirq.PhasedXZGate: 2 * d,
        cirq.MeasurementGate: d,
        cirq.ResetChannel: d,
    }
    return rst.CostDict(gate_cost=gate_cost, moment_cost=moment_cost, op_time=-1)


@functools.lru_cache(maxsize=128)
def _split_cost(smooth: bool, d: int) -> rst.CostDict:
    """Calculates cost to perform a split operation
    Split operations can always be absorbed into a following moment, so the moment cost is null
    """
    if smooth:
        # Measuring in the X-basis costs an extra basis change
        gate_cost: rst.GateCounts = {
            cirq.MeasurementGate: 2 * d + 1,
            cirq.PhasedXZGate: math.ceil((2 * d + 1) / 2),
        }
    else:
        gate_cost = {
            cirq.MeasurementGate: 2 * d + 1,
        }
    return rst.CostDict(gate_cost=gate_cost, moment_cost={}, op_time=-1)


class DefaultLattice(arch.SurfaceArchitecture):
    """The subclass used to represent Dual Species without movement
    It uses lattice surgery operations assumes no correlated decoding
    """

    def __init__(
        self,
        idling: bool = True,
        post_op_correction: bool = True,
        d: int = 7,
        cultivation_repetition: int = 1,
        cultivation_fault_distance: typing.Literal[3, 5] = 3,
        syndrome_rounds: int | None = None,
    ) -> None:
        super().__init__(
            idling=idling,
            post_op_correction=post_op_correction,
            movement=False,
            d=d,
            cultivation_repetition=cultivation_repetition,
            cultivation_fault_distance=cultivation_fault_distance,
            syndrome_rounds=syndrome_rounds,
            fold_cultiv=False,
        )
        self._primitives = cirq.Gateset(
            lcp.Merge,
            lcp.Split,
            lcp.Cultivate,
            lcp.ErrorCorrect,
            lcp.SyndromeExtract,
            cirq.I,
            cirq.H,
            cirq.X,
            cirq.Z,
            cirq.MeasurementGate,
            cirq.ResetChannel,
        )
        self._phys_gate_times = arch.NEUTRAL_GATES.copy()
        del self._phys_gate_times[css.MovementGate]  # Remove MovementGate
        self.__post_init__()

    def split_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        assert isinstance(op.gate, lcp.Split)
        smooth = op.gate.smooth
        cached_cost = _split_cost(smooth, self.d)
        cost_dict = rst.CostDict(
            gate_cost=cached_cost.gate_cost.copy(),
            moment_cost=cached_cost.moment_cost.copy(),
            op_time=cached_cost.op_time,
        )
        op_time = self.total_time(moment_cost_dict=cost_dict.moment_cost)
        cost_dict.op_time = op_time
        return cost_dict

    def merge_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        assert isinstance(op.gate, lcp.Merge)
        k = op.gate.num_qubits()
        cached_cost = _merge_cost(self.d, k, op.gate.smooth)
        cost = rst.CostDict(
            gate_cost=cached_cost.gate_cost.copy(),
            moment_cost=cached_cost.moment_cost.copy(),
            op_time=cached_cost.op_time,
        )
        op_time = self.total_time(moment_cost_dict=cost.moment_cost)
        cost.op_time = op_time
        return cost

    @functools.cached_property
    def _h_cost(self) -> rst.CostDict:
        # See https://arxiv.org/pdf/2312.11605v1 Fig. 2 for details
        gate_cost: rst.GateCounts = (
            collections.Counter({cirq.PhasedXZGate: 2 * self.patch.num_data_qubits})
            + collections.Counter(_merge_cost(d=self.d, k=2, smooth=True).gate_cost)
            + collections.Counter(_merge_cost(d=self.d, k=2, smooth=True).gate_cost)
            + collections.Counter(
                {
                    cirq.MeasurementGate: self.patch.num_physical_qubits,
                    cirq.ResetChannel: self.patch.num_physical_qubits,
                },
            )
        )
        # One Hadamard (GR, Rz, GR), two Merges, two patch-wide Measure/Reset moments
        # Following the prescription in https://arxiv.org/pdf/2312.11605v1 Fig. 2
        moment_cost: rst.GateCounts = dict(
            collections.Counter({cirq.PhasedXZGate: 1})
            + collections.Counter(_merge_cost(d=self.d, k=2, smooth=True).moment_cost)
            + collections.Counter(_merge_cost(d=self.d, k=2, smooth=True).moment_cost)
            + collections.Counter({cirq.MeasurementGate: 2, cirq.ResetChannel: 2})
        )
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    @functools.cached_property
    def _cultivate_t_cost(self) -> rst.CostDict:
        # fold should always be false here
        base_cultivation_cost = copy.copy(
            stf.cultivate(
                dsurface=self.d,
                fold=self.fold_cultiv,
                fault_distance=self.cultivation_fault_distance,
            )
        )

        # No penalties to any base gates
        moment_cost = base_cultivation_cost.parallel
        gate_cost = base_cultivation_cost.serial

        # Apply cultivation repetition penalty
        gate_cost = {gate: cost * self.cultivation_repetition for gate, cost in gate_cost.items()}
        moment_cost = {
            moment: cost * self.cultivation_repetition for moment, cost in moment_cost.items()
        }

        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.op_cost[lcp.Merge] = self.merge_cost
        self.op_cost[lcp.Split] = self.split_cost

    @property
    def __name__(self) -> str:
        return "DualSpeciesNoMovement"


class Superconductor(DefaultLattice):
    """Class to serve as a proxy for superconducting architectures.
    It features a gateset composed of CZ + 1Q
    It's main feature is its fast gate speeds compared to all other architectures
    """

    def __init__(
        self,
        idling: bool = True,
        post_op_correction: bool = True,
        d: int = 7,
        cultivation_repetition: int = 1,
        cultivation_fault_distance: typing.Literal[3, 5] = 3,
        syndrome_rounds: int | None = None,
    ) -> None:
        super().__init__(
            idling=idling,
            post_op_correction=post_op_correction,
            d=d,
            cultivation_repetition=cultivation_repetition,
            cultivation_fault_distance=cultivation_fault_distance,
            syndrome_rounds=syndrome_rounds,
        )
        self._primitives: cirq.Gateset = cirq.Gateset(
            lcp.Merge,
            lcp.Split,
            lcp.Cultivate,
            lcp.ErrorCorrect,
            lcp.SyndromeExtract,
            cirq.I,
            cirq.H,
            cirq.X,
            cirq.Z,
            cirq.MeasurementGate,
            cirq.ResetChannel,
        )
        self._phys_gate_times: dict[rst.GateKey, float] = arch.SUPERCOND_GATES.copy()
        self.__post_init__()

    @property
    def __name__(self) -> str:
        return "Superconductor"
