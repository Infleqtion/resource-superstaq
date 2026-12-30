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
import random
import typing

import cirq
import cirq_superstaq as css
import numpy as np

import resource_superstaq.ftqc.distil as dst
import resource_superstaq.ftqc.layout as lyt
import resource_superstaq.ftqc.logical_code_primitives as lcp
import resource_superstaq.ftqc.stim_functions as stf
import resource_superstaq.typing as rst

from . import architecture


def _physical_move_time(l: float, a: float = 5500, base_cost: float = 200) -> float:
    """Calculates total time (μs) to travel a distance with a constant-acceleration profile.

    Args:
        l: Physical distance in μm.
        a: Acceleration in m/s^2.
        base_cost: Flat overhead each move pays in μs.
    """
    if l < 0:
        raise ValueError("Distance l must be non-negative")
    if a <= 0:
        raise ValueError("Acceleration a must be positive")
    l_m = 10**-6 * l  # convert μm to m
    # a is in m/s^2, so we make sure to convert answer to μs
    return 2 * np.sqrt(l_m / a) * 10**6 + base_cost


def _measurement_zone_move_precompiled(
    dx: int, dy: int, patch_length: int, site_spacing: float
) -> rst.CostDict:
    # A logical Move to a measurement zone
    #   - RShift by one site
    #   - Move measure qubits to zone
    # Current notation denotes the move operation between the logical qubit and the zone itself as arguments
    # Reversing the sequence of moves achieves the inverse and has the same cost
    l1 = 1 * site_spacing
    t1 = _physical_move_time(l1)

    l2_x = abs(dx) * patch_length * site_spacing
    l2_y = abs(dy) * patch_length * site_spacing
    t2 = _physical_move_time(l2_x) + _physical_move_time(l2_y)

    op_time = t1 + t2
    return rst.CostDict(
        gate_cost={css.MovementGate: 2}, moment_cost={css.MovementGate: 2}, op_time=op_time
    )


def _interaction_zone_move_precompiled(
    dx: int, dy: int, patch_length: int, site_spacing: float
) -> rst.CostDict:
    # A logical Move to an interaction zone
    #   - RShift by one site
    #   - Move data qubits to zone
    #   - Squeeze zone qubits
    # Current notation denotes an operation between a logical qubit and the zone itself as arguments
    # Therefore compiled circuits see two logical movement operations to prepare one logical CNOT
    # Reversing the sequence of moves achieves the inverse and has the same cost
    l1 = 1 * site_spacing
    t1 = _physical_move_time(l1)

    l2_x = abs(dx) * patch_length * site_spacing
    l2_y = abs(dy) * patch_length * site_spacing
    t2 = _physical_move_time(l2_x) + _physical_move_time(l2_y)

    # Couldn't we actually just do this in the same move as l2_x?
    l3 = 0.25 * site_spacing  # Squeeze sites for interaction
    t3 = _physical_move_time(l3)
    op_time = t1 + t2 + t3
    return rst.CostDict(
        gate_cost={css.MovementGate: 3}, moment_cost={css.MovementGate: 3}, op_time=op_time
    )


def _inplace_entanglement_move_precompiled(
    dx: int, dy: int, patch_length: int, site_spacing: float, scratch_dx: int, scratch_dy: int
) -> rst.CostDict:
    # A logical CNOT operation performed inplace using movement
    #   - RShift by one unit to get alternating columns of data and ancilla qubits on control and target patches
    #   - Send measure qubits of the target patch to the corner of the array
    #   - Move data qubits from the control patch to the now free space in the target patch
    # Reversing the sequence of moves achieves the inverse and has the same cost

    # Shift -- align columns
    l1 = 1 * site_spacing
    t1 = _physical_move_time(l1)

    # Punt -- Move measure qubits to logical corner
    l2_x = patch_length * abs(scratch_dx) * site_spacing
    l2_y = patch_length * abs(scratch_dy) * site_spacing
    t2 = _physical_move_time(l2_x) + _physical_move_time(l2_y)

    # Interact -- Move datas from ctrl to trgt
    l3_x = patch_length * abs(dx) * site_spacing
    l3_y = patch_length * abs(dy) * site_spacing
    t3 = _physical_move_time(l3_x) + _physical_move_time(l3_y)

    op_time = t1 + t2 + t3
    return rst.CostDict(
        op_time=op_time, gate_cost={css.MovementGate: 3}, moment_cost={css.MovementGate: 3}
    )


class DefaultMovement(architecture.SurfaceArchitecture):
    """Class representing the set of Primitives available with access to movement for transversal operations.
    This default version assumes a single species of neutral atom qubits using a zoned architecture.
    """

    def __init__(
        self,
        idling: bool = False,
        post_op_correction: bool = True,
        d: int = 7,
        fold_cultiv: bool = False,
        cultivation_repetition: int = 1,
        distillation_repetition: int = 1,
        cultivation_fault_distance: typing.Literal[3, 5] = 3,
        syndrome_rounds: int | None = 1,
    ) -> None:
        super().__init__(
            idling=idling,
            post_op_correction=post_op_correction,
            movement=True,
            d=d,
            cultivation_repetition=cultivation_repetition,
            cultivation_fault_distance=cultivation_fault_distance,
            syndrome_rounds=syndrome_rounds,
            fold_cultiv=fold_cultiv,
        )
        self.distillation_repetition = distillation_repetition
        self._primitives = cirq.Gateset(
            lcp.Cultivate,
            lcp.Distil,
            lcp.SyndromeExtract,
            lcp.ErrorCorrect,
            css.MovementGate,
            lcp.ResourceCorrection,
            cirq.CNOT,
            cirq.S,
            cirq.I,
            cirq.X,
            cirq.Z,
            cirq.H,
            cirq.MeasurementGate,
            cirq.ResetChannel,
        )
        self._phys_gate_times = architecture.NEUTRAL_GATES.copy()
        self.__post_init__()

    zone_ops = cirq.Gateset(cirq.CNOT, cirq.MeasurementGate)

    def cnot_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        return self._cnot_cost

    def syndrome_extract_cost(self, op: cirq.Operation, **kwargs: object) -> rst.CostDict:
        # Build from the base cost of Syndrome Extraction by adding movement penalties CZ and Measurement moments
        base_cost = copy.copy(super().syndrome_extract_cost(op))
        moment_cost = base_cost.moment_cost
        gate_cost = base_cost.gate_cost
        moment_cost[css.MovementGate] = 2 * (
            moment_cost[cirq.MeasurementGate] + moment_cost[cirq.CZ]
        )
        gate_cost[css.MovementGate] = moment_cost[css.MovementGate]
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(moment_cost=moment_cost, gate_cost=gate_cost, op_time=op_time)

    @functools.cached_property
    def _cnot_cost(self) -> rst.CostDict:
        gate_cost: rst.GateCounts = {
            cirq.PhasedXZGate: 2 * self.patch.num_data_qubits,
            cirq.CZ: self.patch.num_data_qubits,
        }
        # TODO: Resolve this expense with the fact that in the compiler world, we should already have conjugated to CZ by the time we do CNOT
        moment_cost: rst.GateCounts = {
            cirq.CZ: 1,  # Done in parallel
            cirq.PhasedXZGate: 2,  # 1 to conjugate + 1 to unconjugate
        }
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    @functools.cached_property
    def _h_cost(self) -> rst.CostDict:
        gate_cost: rst.GateCounts = {
            cirq.PhasedXZGate: self.patch.num_data_qubits,
            css.MovementGate: 1,
        }
        # Transversal Hadamard with repermuted qubits
        # Technically the physical repermutation could be carried out digitally because there are no connectivity constraints
        moment_cost: rst.GateCounts = {
            cirq.PhasedXZGate: 1,
            css.MovementGate: 1,
        }
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def correction_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        if not isinstance(op.gate, lcp.ResourceCorrection):
            raise TypeError("Operation is not an instance of ResourceCorrection")
        return self._correction_cost(op.gate._resource)

    def _correction_cost(self, resource: typing.Literal["T", "CCZ"]) -> rst.CostDict:
        # Total time for CCZ correction: t(H) + t(SE) + t(X) + t(SE) + 3 * t(CNOT) * t(SE) + t(H)
        # (can parallelize H gates, X gates, but 3 pairwise CNOTS means we have to do each one
        # sequentially) This means that the moment cost of this correction is one H moment cost, one
        # X moment cost, 3 CNOT moment costs, and one H moment cost, while the overall gate cost is
        # 3 hadamards, 3 X gates, 3 CNOT gates, and 3 hadamards Also flip a coin for both
        # corrections
        # 1: H, SE(n), X, SE(n), IZ, CNOT(0, 1), IZ, SE(n), IZ, CNOT(1, 2), IZ, SE(n), H, SE(n)
        # 2: H, SE(n), X, SE(n), IZ, CNOT(0, 2), IZ, SE(n), IZ, CNOT(1, 2), IZ, SE(n), H, SE(n)
        # H  SE  C  SE  C  SE         H  SE
        # H  SE  X  SE  |      C  SE  H  SE
        # H  SE         X  SE  X  SE  H  SE
        # We only count 4 rounds of syndrome extraction here since the 5th is added as a post-op
        # correction
        outcome = random.randint(0, 1)
        if resource == "T":
            if outcome:
                return rst.CostDict(op_time=0.0, gate_cost={}, moment_cost={})
            else:
                return self._s_cost
        if outcome:
            return rst.CostDict(op_time=0.0, gate_cost={}, moment_cost={})
        else:
            h_gate_cost = collections.Counter(self._h_cost.gate_cost)
            x_gate_cost = collections.Counter(self._x_cost.gate_cost)
            cnot_gate_cost = collections.Counter(self._cnot_cost.gate_cost)
            qubit = cirq.LineQubit(0)
            se_costs_dict = self.syndrome_extract_cost(
                lcp.SyndromeExtract(num_qubits=1, rounds=self.rounds).on(qubit)
            )
            se_gate_cost = se_costs_dict.gate_cost
            overall_gate_cost: collections.Counter[rst.GateKey] = collections.Counter()
            overall_gate_cost += h_gate_cost
            overall_gate_cost += x_gate_cost
            overall_gate_cost += cnot_gate_cost
            overall_gate_cost += h_gate_cost
            # We do 3 of each of these gates
            for gate in overall_gate_cost:
                overall_gate_cost[gate] *= 3
            # We do 3 syndrome extractions after the first set of hadamards and then 2 after
            # each of the 3 CNOTs
            for gate in se_gate_cost:
                se_gate_cost[gate] *= 9
            overall_gate_cost += se_gate_cost

            h_moment_cost = collections.Counter(self._h_cost.moment_cost)
            x_moment_cost = collections.Counter(self._x_cost.moment_cost)
            cnot_moment_cost = collections.Counter(self._cnot_cost.moment_cost)
            se_moment_cost = collections.Counter(se_costs_dict.moment_cost)
            # CNOT cost is multiplied by 3 since those gates must happen serially
            for gate in cnot_moment_cost:
                cnot_moment_cost[gate] *= 3
            for gate in se_moment_cost:
                se_moment_cost[gate] *= 4
            overall_moment_cost = (
                h_moment_cost + x_moment_cost + cnot_moment_cost + h_moment_cost + se_moment_cost
            )
            # CNOT cost is multiplied by 3 since those gates must happen serially
            h_time = self._h_cost.op_time
            x_time = self._x_cost.op_time
            cnot_time = self._cnot_cost.op_time
            se_time = se_costs_dict.op_time
            total_time = h_time + x_time + 3 * cnot_time + h_time + 4 * se_time
            return rst.CostDict(
                op_time=total_time, gate_cost=overall_gate_cost, moment_cost=overall_moment_cost
            )

    def s_cost(self, op: cirq.Operation, **kwargs: object) -> rst.CostDict:
        return self._s_cost

    @functools.cached_property
    def _s_cost(self) -> rst.CostDict:
        """Resources the fold transversal S gate from https://arxiv.org/pdf/2412.01391.
        It looks like one Syndrome Extraction round with some CNOT gates across the main diagonal, as well as some physical S/Sdg gates.
        """
        # precompute syndrome extraction cost
        se_cost = self.syndrome_extract_cost(lcp.SyndromeExtract(1, 1).on(cirq.GridQubit(0, 0)))
        # Add the half-cycle fold to the Syndrome Extract gate cost
        gates_from_syndrome = se_cost.gate_cost
        gates_from_middle_fold: rst.GateCounts = {
            cirq.CZ: (self.d - 1) ** 2,
            cirq.PhasedXZGate: self.d,
            css.MovementGate: 2,
        }
        gate_cost = collections.Counter(gates_from_syndrome) + collections.Counter(
            gates_from_middle_fold
        )

        # Add the half-cycle fold to the Syndrome Extract moment cost
        moments_from_syndrome = se_cost.moment_cost
        moments_from_middle_fold: rst.GateCounts = {
            cirq.CZ: 1,
            cirq.PhasedXZGate: 1,
            css.MovementGate: 2,
        }
        moment_cost = collections.Counter(moments_from_syndrome) + collections.Counter(
            moments_from_middle_fold
        )
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def move_cost(
        self, op: cirq.GateOperation, layout: lyt.MovementLayout, **kwargs: object
    ) -> rst.CostDict:
        """
        Costs for pre-compiled movement patterns for types of logical moves
        - Moves to/from an interaction zone to accomplish a logical CNOT
        - Moves to/from a measurement zone to accomplish a logical Measurement
        - Moves between logical qubit patches to accomplish a logical CNOT with inplace entanglement
        Total time is a function of physical distance is given by equation (1) of https://arxiv.org/pdf/2505.15907
        The SITE_SPACING parameter gives the distance in microns between qubits that are nearest neighbor in the atom array
        Moves with vertical and horizontal components get penalized independently for each direction
        """
        ctrl, trgt = op.qubits
        if not (isinstance(ctrl, cirq.GridQubit) and isinstance(trgt, cirq.GridQubit)):
            raise TypeError("Operation qubits must be instances of cirq.GridQubit")
        move_type = layout.layout_graph.nodes[trgt]["patch_type"]
        site_spacing = layout.site_spacing
        dx = abs(trgt.col - ctrl.col)  # number of logical patches horizontally
        dy = abs(trgt.row - ctrl.row)  # number of logical patches vertically
        patch_length = 2 * self.d
        if move_type == "mzone":
            return _measurement_zone_move_precompiled(
                dx=dx, dy=dy, patch_length=patch_length, site_spacing=site_spacing
            )
        elif move_type == "izone":
            return _interaction_zone_move_precompiled(
                dx=dx, dy=dy, patch_length=patch_length, site_spacing=site_spacing
            )
        else:
            bottom_right = max(layout.layout_graph.nodes)
            # +1 accounts for one extra unit to get to the corner from the bottom right
            scratch_dx = abs(bottom_right.col - trgt.row) + 1
            scratch_dy = abs(bottom_right.row - trgt.row) + 1
            return _inplace_entanglement_move_precompiled(
                dx=dx,
                dy=dy,
                patch_length=patch_length,
                site_spacing=site_spacing,
                scratch_dx=scratch_dx,
                scratch_dy=scratch_dy,
            )

    @functools.cached_property
    def _cultivate_t_cost(self) -> rst.CostDict:
        base_cultivation_cost = copy.copy(
            stf.cultivate(
                dsurface=self.d,
                fold=self.fold_cultiv,
                fault_distance=self.cultivation_fault_distance,
            )
        )
        # Penalize all Measure and CZ moments with QubitPermutationGates
        # Each penalized moment gets penalized with two Moves
        moment_cost = base_cultivation_cost.parallel
        penalties = 2 * (moment_cost.get(cirq.CZ, 0) + moment_cost.get(cirq.MeasurementGate, 0))
        moment_cost[css.MovementGate] = penalties

        # Adjust gate cost to reflect Moves
        gate_cost = base_cultivation_cost.serial
        gate_cost[css.MovementGate] = penalties

        # Apply cultivation repetition penalty
        gate_cost = {gate: cost * self.cultivation_repetition for gate, cost in gate_cost.items()}
        moment_cost = {
            moment: cost * self.cultivation_repetition for moment, cost in moment_cost.items()
        }

        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    @functools.cached_property
    def _cultivate_y_cost(self) -> rst.CostDict:
        base_cultivation_cost = copy.copy(super()._cultivate_y_cost)
        # To get the updated cost for the zoned architecture, just add movement where necessary
        new_moment_cost = base_cultivation_cost.moment_cost.copy()
        new_gate_cost = base_cultivation_cost.gate_cost.copy()
        movements_to_add = sum(
            v for k, v in new_moment_cost.items() if k is cirq.MeasurementGate or k is cirq.CZ
        )
        new_moment_cost[css.MovementGate] = movements_to_add
        new_gate_cost[css.MovementGate] = movements_to_add
        new_time = self.total_time(new_moment_cost)
        return rst.CostDict(op_time=new_time, gate_cost=new_gate_cost, moment_cost=new_moment_cost)

    def distil_cost(
        self, op: cirq.GateOperation, layout: lyt.MovementDistillery, **kwargs: object
    ) -> rst.CostDict:
        if not isinstance(op.gate, lcp.Distil):
            raise TypeError("Operation is not an instance of Distil")
        if not isinstance(layout, lyt.MovementDistillery):
            raise TypeError("layout must be a MovementDistillery for distil_cost().")
        return self._distil_cost(op.gate._resource, layout=layout)

    def _distil_cost(
        self, resource: typing.Literal["T", "CCZ"], layout: lyt.MovementDistillery
    ) -> rst.CostDict:
        # Calculates cost for single repetition based on precompiled circuit
        base_cost = dst.precompute_distil_cost(resource=resource, layout=layout, arc=self)
        op_time = base_cost.op_time * self.distillation_repetition
        moment_cost = collections.Counter(
            {key: val * self.distillation_repetition for key, val in base_cost.moment_cost.items()}
        )
        gate_cost = collections.Counter(
            {key: val * self.distillation_repetition for key, val in base_cost.gate_cost.items()}
        )
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.op_cost[type(cirq.CNOT)] = self.cnot_cost
        self.op_cost[type(cirq.S)] = self.s_cost
        self.op_cost[css.MovementGate] = self.move_cost
        self.op_cost[lcp.Distil] = self.distil_cost
        self.op_cost[lcp.ResourceCorrection] = self.correction_cost

    @property
    def __name__(self) -> str:
        return "SingleSpeciesMovement"


class DualSpeciesMovement(DefaultMovement):
    """Architecture that gets the best of both worlds.
    Atoms of different species can be shuttled along alleyways to get close enough to entangle
    Inplace entanglement and readout are achieved via dual species (and possibly hiding beams)
    CZ gates take place between nearest neighbor physical qubits
    S and CNOT costs are the same as DefaultMovement
    SyndromeExtraction has no movement penalties
    Gidney Cultivation has no movement penalty
    Yale Cultivation penalizes each CZ with one move to penalize long-range interactions
    -
    """

    alley_ops = cirq.Gateset(cirq.CNOT)
    zone_ops = cirq.Gateset()

    # Syndrome Extract from Lattice Surgery
    def syndrome_extract_cost(self, op: cirq.Operation, **kwargs: object) -> rst.CostDict:
        # Get the syndrome extraction cost without the atom shuttling
        cost_dict = architecture._syndrome_extract_cost(
            rounds=self.rounds, num_logical_qubits=len(op.qubits), patch=self.patch
        )
        cost_dict.op_time = self.total_time(cost_dict.moment_cost)
        return cost_dict

    # Cultivate from Lattice Surgery
    @functools.cached_property
    def _cultivate_t_cost(self) -> rst.CostDict:
        """Cached property for the cultivation circuit having the relevant parameters: code distance (d) and movement
        Values are multiplied by the repeat factor for the architecture instance
        """
        base_cultivation_cost = copy.copy(
            stf.cultivate(
                dsurface=self.d,
                fold=self.fold_cultiv,
                fault_distance=self.cultivation_fault_distance,
            )
        )
        gate_cost = base_cultivation_cost.serial
        moment_cost = base_cultivation_cost.parallel
        if self.fold_cultiv:
            moment_cost[css.MovementGate] = 1 * moment_cost.get(cirq.CZ, 0)
            gate_cost[css.MovementGate] = 1 * moment_cost.get(cirq.CZ, 0)

        gate_cost = {gate: cost * self.cultivation_repetition for gate, cost in gate_cost.items()}
        moment_cost = {
            moment: cost * self.cultivation_repetition for moment, cost in moment_cost.items()
        }
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    @functools.cached_property
    def _cultivate_y_cost(self) -> rst.CostDict:
        # Nearest neighbor Gidney style, so no movement penalty
        return architecture.SurfaceArchitecture._cultivate_y_cost.__get__(self, type(self))

    # Measurement from Lattice Surgery
    @functools.cached_property
    def _measure_cost(self) -> rst.CostDict:
        gate_cost: rst.GateCounts = {cirq.MeasurementGate: self.patch.num_data_qubits}
        moment_cost: rst.GateCounts = {cirq.MeasurementGate: 1}
        op_time: float = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    @property
    def __name__(self) -> str:
        return "DualSpeciesMovement"


class MeasureZonesOnly(DefaultMovement):
    """A movement-based Architecture with a Measurement Zone
    Atoms can be shuttled along alleyways to get close to each other
    Inplace entanglement is enabled through the use of hiding, avoiding the Interaction Zone
    CZ gates can take place with nearest-neighbor physical qubits
    S and CNOT costs are the same as DefaultMovement
    SyndromeExtraction and Cultivate have a movement penalty for each Measurement
    Yale Cultivation penalizes each CZ with one move to penalize long-range interactions
    """

    zone_ops = cirq.Gateset(cirq.MeasurementGate)
    alley_ops = cirq.Gateset(cirq.CNOT)

    # TODO: How do we do S gates here?
    #       a) Perform S with fold transversal S gate enabled by motion
    #       b) Cultivate S with "inplace" procedure (Class must inherit from Lattice)
    # For now, I am going with option a), which is the same as DefaultMovement

    def syndrome_extract_cost(self, op: cirq.Operation, **kwargs: object) -> rst.CostDict:
        """Uses lattice surgery Syndrome Extraction but adds moves associated with the measurements.
        Since this class is a Movement architecture, its rounds should be low, in accordance with the promise of correlated decoding.
        """
        base_cost = architecture._syndrome_extract_cost(
            rounds=self.rounds, num_logical_qubits=len(op.qubits), patch=self.patch
        )
        moment_cost = base_cost.moment_cost
        gate_cost = base_cost.gate_cost
        moment_cost[css.MovementGate] = 2 * moment_cost.get(cirq.MeasurementGate, 0)
        gate_cost[css.MovementGate] = moment_cost[css.MovementGate]
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(moment_cost=moment_cost, gate_cost=gate_cost, op_time=op_time)

    @functools.cached_property
    def _cultivate_t_cost(self) -> rst.CostDict:
        base_cultivation_cost = copy.copy(
            stf.cultivate(
                dsurface=self.d,
                fold=self.fold_cultiv,
                fault_distance=self.cultivation_fault_distance,
            )
        )
        gate_cost = base_cultivation_cost.serial
        moment_cost = base_cultivation_cost.parallel
        if self.fold_cultiv:
            # Penalize CZ by half
            moment_cost[css.MovementGate] = 1 * moment_cost.get(cirq.CZ, 0)
            gate_cost[css.MovementGate] = moment_cost[css.MovementGate]
        else:
            # Do not penalize at all
            moment_cost[css.MovementGate] = 0
            gate_cost[css.MovementGate] = 0
        # Penalize Measure by two moves per Measure to represent going to/from an Measurement Zone
        moment_cost[css.MovementGate] += 2 * moment_cost.get(cirq.MeasurementGate, 0)
        gate_cost[css.MovementGate] += 2 * moment_cost.get(cirq.MeasurementGate, 0)

        gate_cost = {gate: cost * self.cultivation_repetition for gate, cost in gate_cost.items()}
        moment_cost = {
            moment: cost * self.cultivation_repetition for moment, cost in moment_cost.items()
        }
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    @functools.cached_property
    def _cultivate_y_cost(self) -> rst.CostDict:
        base_cultivation_cost = copy.copy(super()._cultivate_y_cost)
        # Penalize measurements but not entangling gates
        new_moment_cost = copy.copy(base_cultivation_cost.moment_cost)
        new_gate_cost = copy.copy(base_cultivation_cost.gate_cost)
        movements_to_add = sum(v for k, v in new_moment_cost.items() if k is cirq.MeasurementGate)
        new_moment_cost[css.MovementGate] = movements_to_add
        new_gate_cost[css.MovementGate] = movements_to_add
        new_time = self.total_time(new_moment_cost)
        return rst.CostDict(op_time=new_time, gate_cost=new_gate_cost, moment_cost=new_moment_cost)

    @property
    def __name__(self) -> str:
        return "ReadoutZonesOnly"
