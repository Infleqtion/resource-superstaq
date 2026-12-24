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
import typing
from functools import cached_property

import cirq
import cirq_superstaq as css
import qldpc
import sympy

import resource_superstaq.ftqc.architecture as arch
import resource_superstaq.ftqc.logical_code_primitives as lcp
import resource_superstaq.typing as rst


def _fixed_bicycle_chain_code() -> qldpc.codes.quantum.BBCode:
    """Construct the BB code using the polynomial in https://arxiv.org/abs/2606.25011."""
    x, y = sympy.Symbol("x"), sympy.Symbol("y")
    orders = {x: 4, y: 7}
    poly_a = 1 + y**3 + x * y**2 + x * y**4
    poly_b = 1 + y**-3 + x**-1 * y**-2 + x**-1 * y**-4
    code = qldpc.codes.BBCode(orders, poly_a, poly_b)
    return code


class BicycleChainArchitecture(arch.Architecture):
    """Bicycle Chain Architecture based on https://arxiv.org/pdf/2606.25011.
    The cost model assumes the [[56, 8, 6]] bicycle chain
    code family and is not intended for arbitrary BB codes.

    This model does not currently account for physical move sequences within an atom array.
    It merely assumes that all moves take the same amount of time.
        - Moves to and from zones take one unit
        - Cyclic shifts (QubitPermutationGate) take two moves
        - CNOT takes two moves (to bring blocks together and apart)
        - Syndrome Extraction takes eight moves per round

    The outer RUS component of RZ injection is assumed to be handled already.
    The inner RUS procedure follows a user-specified number of repetitions.

    Rz state preparation assumes three TMR partitions,
    independent of rotation angle. Initial data qubit resets
    are not included in the preparation cost.

    Block operations are assumed to act on complete code
    blocks. Block membership is handled by the compiler.

    Physical qubit accounting and layout-dependent movement
    costs are not currently supported.
    """

    def __init__(
        self,
        syndrome_rounds: int = 1,
        state_prep_repetition: int = 1,
    ):
        self.syndrome_rounds = syndrome_rounds
        self.state_prep_repetition = state_prep_repetition
        code = _fixed_bicycle_chain_code()
        super().__init__(code, distance_to_use=6)
        self._primitives = cirq.Gateset(
            lcp.BlockCNOT,
            lcp.BlockH,
            lcp.BlockS,
            lcp.BlockSyndromeExtract,
            lcp.BlockRzPrep,
            lcp.BlockMeasure,
            lcp.BlockReset,
            cirq.QubitPermutationGate,  # captures logical repermutation
            css.MovementGate,
        )
        self._phys_gate_times = arch.NEUTRAL_GATES.copy()

    def __post_init__(self) -> None:
        self.op_cost = {
            lcp.BlockCNOT: self.cnot_cost,
            lcp.BlockH: self.h_cost,
            lcp.BlockS: self.s_cost,
            lcp.BlockSyndromeExtract: self.syndrome_extract_cost,
            lcp.BlockRzPrep: self.rz_prep_cost,
            lcp.BlockMeasure: self.block_measure_cost,
            lcp.BlockReset: self.reset_channel_cost,
            cirq.QubitPermutationGate: self.permutation_cost,
            css.MovementGate: self.move_cost,
        }

    @property
    def rounds(self) -> int:
        return self.syndrome_rounds

    @cached_property
    def _cnot_cost(self) -> rst.CostDict:
        data_qubits = len(self._code)
        gate_cost: rst.GateCounts = {
            cirq.PhasedXZGate: 2 * data_qubits,
            cirq.CZ: data_qubits,
            css.MovementGate: 2,  # Assuming move together then apart
        }
        moment_cost: rst.GateCounts = {
            cirq.CZ: 1,  # Done in parallel
            cirq.PhasedXZGate: 2,
            css.MovementGate: 2,  # Assuming move together then apart
        }
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def cnot_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        return self._cnot_cost

    @cached_property
    def _syndrome_extract_cost(self) -> rst.CostDict:
        # Assuming an SE schedule is eight moments, based on paper
        rounds = self.syndrome_rounds
        data_qubits = len(self._code)
        syndrome_depth = 8  # From the paper
        # Unoptimized CNOT-CZ decomposition
        gate_cost: rst.GateCounts = {
            cirq.PhasedXZGate: data_qubits * rounds * (2 * syndrome_depth + 1),
            cirq.CZ: data_qubits * syndrome_depth * rounds,
            css.MovementGate: syndrome_depth * rounds,
            cirq.MeasurementGate: data_qubits * rounds,
            cirq.ResetChannel: data_qubits * rounds,
        }
        moment_cost: rst.GateCounts = {
            cirq.PhasedXZGate: (2 * syndrome_depth + 2) * rounds,
            cirq.CZ: syndrome_depth * rounds,
            css.MovementGate: syndrome_depth * rounds,
            cirq.MeasurementGate: rounds,
            cirq.ResetChannel: rounds,
        }
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, gate_cost=gate_cost, moment_cost=moment_cost)

    def syndrome_extract_cost(self, op: cirq.Operation, **kwargs: object) -> rst.CostDict:
        return self._syndrome_extract_cost

    @cached_property
    def _z_syndrome_extract_cost(self) -> rst.CostDict:
        # Single round of Z-only syndrome extraction
        data_qubits = len(self._code)
        ancilla_qubits = data_qubits // 2
        syndrome_depth = 8

        # Unoptimized CNOT-CZ decomposition
        gate_cost: rst.GateCounts = {
            cirq.PhasedXZGate: 2 * ancilla_qubits * syndrome_depth,
            cirq.CZ: ancilla_qubits * syndrome_depth,
            css.MovementGate: syndrome_depth,
            cirq.MeasurementGate: ancilla_qubits,
            cirq.ResetChannel: ancilla_qubits,
        }
        moment_cost: rst.GateCounts = {
            cirq.PhasedXZGate: 2 * syndrome_depth,
            cirq.CZ: syndrome_depth,
            css.MovementGate: syndrome_depth,
            cirq.MeasurementGate: 1,
            cirq.ResetChannel: 1,
        }
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(
            op_time=op_time,
            gate_cost=gate_cost,
            moment_cost=moment_cost,
        )

    def _tmr_cost(self, m: int, k: int, partitions: int) -> rst.CostDict:
        cz_count = 2 * k * (m - partitions)
        cz_depth = 2 * (math.ceil(m / partitions) - 1)

        tmr_gate_cost: rst.GateCounts = {
            cirq.PhasedXZGate: 2 * cz_count + k * partitions,
            cirq.CZ: cz_count,
        }

        tmr_moment_cost: rst.GateCounts = {
            cirq.PhasedXZGate: 2 * cz_depth + 1,
            cirq.CZ: cz_depth,
        }
        op_time = self.total_time(moment_cost_dict=tmr_moment_cost)
        return rst.CostDict(op_time=op_time, gate_cost=tmr_gate_cost, moment_cost=tmr_moment_cost)

    def _block_measure_cost(self, basis: typing.Literal["X", "Z"]) -> rst.CostDict:
        gate_cost: rst.GateCounts = {cirq.MeasurementGate: len(self._code)}
        moment_cost: rst.GateCounts = {cirq.MeasurementGate: 1}
        if basis == "X":
            gate_cost[cirq.PhasedXZGate] = len(self._code)
            moment_cost[cirq.PhasedXZGate] = 1
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def block_measure_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        if not isinstance(op.gate, lcp.BlockMeasure):
            raise TypeError("Operation is not an instance of BlockMeasure")
        return self._block_measure_cost(op.gate.basis)

    @cached_property
    def _h_cost(self) -> rst.CostDict:
        gate_cost: rst.GateCounts = {cirq.PhasedXZGate: len(self._code)}
        moment_cost: rst.GateCounts = {cirq.PhasedXZGate: 1}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def h_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        return self._h_cost

    @cached_property
    def _s_cost(self) -> rst.CostDict:
        gate_cost: rst.GateCounts = {cirq.PhasedXZGate: len(self._code)}
        moment_cost: rst.GateCounts = {cirq.PhasedXZGate: 1}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def s_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        return self._s_cost

    @cached_property
    def _permutation_cost(self) -> rst.CostDict:
        gate_cost: rst.GateCounts = {css.MovementGate: 2}
        moment_cost: rst.GateCounts = {css.MovementGate: 2}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def permutation_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        """Cost to implement a cyclic shift operation, which permutes logical qubits within a patch.
        Assumes two moves are used to carry it out.
        """
        return self._permutation_cost

    @cached_property
    def _move_cost(self) -> rst.CostDict:
        gate_cost: rst.GateCounts = {css.MovementGate: 1}
        moment_cost: rst.GateCounts = {css.MovementGate: 1}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def move_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        """Cost to move in/out of a zone, assumed to be handled higher in stack"""
        return self._move_cost

    def reset_channel_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        """Cost to reset all data qubits in a block, not including syndrome extraction."""
        gate_cost: rst.GateCounts = {cirq.ResetChannel: len(self._code)}
        moment_cost: rst.GateCounts = {cirq.ResetChannel: 1}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    @cached_property
    def _rz_prep_cost(self) -> rst.CostDict:
        syndrome_extraction_cost = self._syndrome_extract_cost
        n = len(self._code)
        k = self._code.dimension
        m = n // k
        partitions = 3
        tmr_cost = self._tmr_cost(m, k, partitions)
        prep_plus_cost = rst.CostDict(
            op_time=0.0, gate_cost={cirq.PhasedXZGate: n}, moment_cost={cirq.PhasedXZGate: 1}
        )
        z_syndrome_extract_cost = self._z_syndrome_extract_cost

        costs = [
            prep_plus_cost,
            z_syndrome_extract_cost,
            tmr_cost,
            syndrome_extraction_cost,
        ]

        gate_cost = sum(
            (collections.Counter(c.gate_cost) for c in costs),
            collections.Counter(),
        )
        moment_cost = sum(
            (collections.Counter(c.moment_cost) for c in costs),
            collections.Counter(),
        )

        # Adjust for expected repetitions
        scaled_gate_cost = {k: v * self.state_prep_repetition for k, v in gate_cost.items()}
        scaled_moment_cost = {k: v * self.state_prep_repetition for k, v in moment_cost.items()}
        op_time = self.total_time(moment_cost_dict=scaled_moment_cost)
        return rst.CostDict(
            op_time=op_time, moment_cost=scaled_moment_cost, gate_cost=scaled_gate_cost
        )

    def rz_prep_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        """Cost to prepare an Rz state where each logical qubit gets a unique angle.
        Assumes the angle doubling injection loop is handled outside.
        Assumes a user-specified repetition rate for the internal state preparation loop.
        """
        return self._rz_prep_cost

    @property
    def __name__(self) -> str:
        return "BicycleChainSTAR"
