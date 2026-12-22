import architecture as arch
import lattice_surgery_primitives as lsp
import qldpc
import cirq
import typing
import cirq_superstaq as css
import resource_superstaq.typing as rst
import collections
import math



@cirq.value_equality(distinct_child_types=True)
class BlockGate(cirq.Gate):
    """Base class for block-level logical operations."""

    def __init__(self, num_logical_qubits: int) -> None:
        if num_logical_qubits < 1:
            raise ValueError("Block size must be positive.")
        self.num_logical_qubits = num_logical_qubits

    def _num_qubits_(self) -> int:
        return self.num_logical_qubits

    def __str__(self) -> str:
        return type(self).__name__

    def __repr__(self) -> str:
        return (
            f"lsp.{type(self).__name__}"
            f"(num_logical_qubits={self.num_logical_qubits})"
        )

    # TODO: fixing the typing on this will probably be annoying
    # Maybe just hashable?
    def _json_dict_(self) -> dict[str, int | tuple[float, ...] | typing.Literal["X", "Z"]]:
        return {"num_logical_qubits": self.num_logical_qubits}

    @classmethod
    def _json_namespace_(cls) -> str:
        return "lsp"

    def _value_equality_values_(self) -> int | tuple[float, ...] | tuple[int, typing.Literal["X", "Z"]]:
        return self.num_logical_qubits

class BlockCNOT(BlockGate):
    """CNOT operation between two patches containing multiple logical qubits"""
    def _num_qubits_(self) -> int:
        return 2*self.num_logical_qubits

class BlockH(BlockGate):
    """H operation within a block of logical qubits"""

class BlockS(BlockGate):
    """S operation within a block of logical qubits"""

class BlockSyndromeExtract(BlockGate):
    """Syndrome Extraction operation with a block of logical qubits"""

class BlockMeasure(BlockGate):
    """Measurement operation over multiple logical qubits in a QEC patch"""
    def __init__(self, num_logical_qubits, basis: typing.Literal["X", "Z"] = "Z"):
        self.basis = basis
        super().__init__(num_logical_qubits)

    def __str__(self):
        return f"BlockMeasure({self.num_logical_qubits}, {self.basis})"
    def _json_dict_(self) -> dict[str, int | tuple[float, ...] | typing.Literal["X", "Z"]]:
        return {
            "num_logical_qubits": self.num_logical_qubits,
            "basis": self.basis
        }
    def __repr__(self) -> str:
        return (
            f"lsp.BlockMeasure(num_logical_qubits={self.num_logical_qubits}, "
            f"basis={self.basis!r})"
        )

    def _value_equality_values_(self) -> tuple[int, typing.Literal["X", "Z"]]:
        return (self.num_logical_qubits, self.basis)

class BlockReset(BlockGate):
    """Reset operation over multiple logical qubits in a QEC patch"""

class BlockRzPrep(BlockGate):
    """Prepare a block of logical RZ states across a QEC patch."""

    def __init__(
        self,
        num_logical_qubits: int,
        thetas: typing.Sequence[float],
    ) -> None:
        # TODO: Consider inferring num_logical_qubits over explicit description
        if len(thetas) != num_logical_qubits:
            raise ValueError(
                "Must have theta for every logical qubit in the patch"
            )
        self.thetas = tuple(thetas)
        super().__init__(num_logical_qubits=num_logical_qubits)

    def __str__(self) -> str:
        return f"BlockRzPrep({self.num_logical_qubits}, {self.thetas})"

    def _json_dict_(self) -> dict[str, int | tuple[float, ...] | typing.Literal["X", "Z"]]:
        return {
            "thetas": self.thetas,
            "num_logical_qubits": self.num_logical_qubits,
        }

    def __repr__(self) -> str:
        return (
            f"lsp.BlockRzPrep(thetas={self.thetas}, "
            f"num_logical_qubits={self.num_logical_qubits})"
        )

    def _value_equality_values_(self) -> tuple[float, ...]:
        return self.thetas


class BicycleChainArchitecture(arch.Architecture):
    ## Current assumptions, simplifications, etc
    # No careful movement is currently happening. I would like to wait for putting together the new layout class
    # All moves of ANY type cost the same amount of time
    # The repetition rate of preparing a state in the logical X-basis is an input parameter, like cultivation repetition
    # but it would be nice to have it derivable from a model
    # For logical CNOT, I assume you have to do a single move within the entangling zone to line up qubits
    # I wrote this `BlockGate` thing to capture my assumption that the compiler above would be responsible for handling the distinction between logical qubits and code patches
    def __init__(
            self, 
            code: qldpc.codes.quantum.BBCode, 
            syndrome_rounds: int = 1,
            state_prep_repetition: int = 1,
        ):
        self.syndrome_rounds = syndrome_rounds
        self.state_prep_repetition = state_prep_repetition
        super().__init__(code, distance_to_use=6)
        self._primitives = cirq.Gateset(
            BlockCNOT,
            BlockH,
            BlockS,
            BlockSyndromeExtract,
            BlockRzPrep,
            BlockMeasure,
            BlockReset,
            cirq.QubitPermutationGate,  # captures logical repermutation
            css.MovementGate,
        )
        self._phys_gate_times = arch.NEUTRAL_GATES.copy()

    def __post_init__(self) -> None:
        self.op_cost = {
            BlockCNOT: self.cnot_cost,
            BlockH: self.h_cost,
            BlockS: self.s_cost,
            BlockSyndromeExtract: self.syndrome_extract_cost,
            BlockRzPrep: self.rz_prep_cost,
            BlockMeasure: self.measure_cost,
            BlockReset: self.reset_channel_cost,
            cirq.QubitPermutationGate: self.permutation_cost,
            css.MovementGate: self.move_cost,
        }

    @property
    def _cnot_cost(self) -> rst.CostDict: 
        data_qubits = len(self._code)
        gate_cost: rst.GateCounts = {
            cirq.PhasedXZGate: 2*data_qubits,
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

    @property
    def _syndrome_extract_cost(self) -> rst.CostDict:
        # Assuming an SE schedule is eight moments, based on paper
        rounds = self.syndrome_rounds
        data_qubits = len(self._code)
        syndrome_depth = 8  # From the paper
        # Unoptimized CNOT-CZ decomposition
        gate_cost: rst.GateCounts = {
            cirq.PhasedXZGate: data_qubits*rounds*(2*syndrome_depth+1),
            cirq.CZ: data_qubits*syndrome_depth*rounds,
            css.MovementGate: syndrome_depth*rounds,
            cirq.MeasurementGate: data_qubits*rounds,
            cirq.ResetChannel: data_qubits*rounds,
        }
        moment_cost: rst.GateCounts = {
            cirq.PhasedXZGate: (2 * syndrome_depth + 2) * rounds,
            cirq.CZ: syndrome_depth*rounds,
            css.MovementGate: syndrome_depth*rounds,
            cirq.MeasurementGate: rounds,
            cirq.ResetChannel: rounds,
        }
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, gate_cost=gate_cost, moment_cost=moment_cost)
    def syndrome_extract_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        return self._syndrome_extract_cost
        
    @property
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

        tmr_gate_cost = collections.Counter({
            cirq.PhasedXZGate: 2 * cz_count + k * partitions,
            cirq.CZ: cz_count,
        })

        tmr_moment_cost = collections.Counter({
            cirq.PhasedXZGate: 2 * cz_depth + 1,
            cirq.CZ: cz_depth,
        })
        op_time = self.total_time(moment_cost_dict=tmr_moment_cost)
        return rst.CostDict(op_time=op_time, gate_cost=tmr_gate_cost, moment_cost=tmr_moment_cost)
    
    def _measure_cost(self, basis: typing.Literal["X", "Z"]) -> rst.CostDict:
        gate_cost: rst.GateCounts = {cirq.MeasurementGate: len(self._code)}
        moment_cost: rst.GateCounts = {cirq.MeasurementGate: 1}
        if basis == "X":
            gate_cost[cirq.PhasedXZGate] = len(self._code)
            moment_cost[cirq.PhasedXZGate] = 1
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)
    
    def measure_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        if not isinstance(op.gate, BlockMeasure):
            raise ValueError("Operation is not an instance of BlockMeasure")
        return self._measure_cost(op.gate.basis)
    
    @property
    def _h_cost(self):
        gate_cost: rst.GateCounts = {cirq.PhasedXZGate: len(self._code)}
        moment_cost: rst.GateCounts = {cirq.PhasedXZGate: 1}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)
    def h_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        return self._h_cost
    
    @property
    def _s_cost(self):
        gate_cost: rst.GateCounts = {cirq.PhasedXZGate: len(self._code)}
        moment_cost: rst.GateCounts = {cirq.PhasedXZGate: 1}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)
    def s_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        return self._s_cost
    
    @property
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
    
    @property
    def _move_cost(self):
        gate_cost: rst.GateCounts = {css.MovementGate: 1}
        moment_cost: rst.GateCounts = {css.MovementGate : 1}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)
    def move_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        return self._move_cost
    
    def reset_channel_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        """Cost to reset all data qubits in a block, not including syndrome extraction."""
        gate_cost: rst.GateCounts = {cirq.ResetChannel: len(self._code)}
        moment_cost: rst.GateCounts = {cirq.ResetChannel: 1}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)
    
    @property
    def _rz_prep_cost(self) -> rst.CostDict:
        # Rzz-type gates on groups of qubits
        # Assuming no further moves are needed
        # TODO: Figure if Resets need to be added

        syndrome_exctraction_cost = self._syndrome_extract_cost
        n = len(self._code)
        k = self._code.dimension
        m = n // k
        partitions = 3
        tmr_cost = self._tmr_cost(m, k, partitions)
        prep_plus_cost = rst.CostDict(op_time=0.0, gate_cost={cirq.PhasedXZGate: n}, moment_cost={cirq.PhasedXZGate: 1})
        z_syndrome_extract_cost = self._z_syndrome_extract_cost

        costs = [
            prep_plus_cost,
            z_syndrome_extract_cost,
            tmr_cost,
            syndrome_exctraction_cost,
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
        gate_cost = {k: v*self.state_prep_repetition for k, v in gate_cost.items()}
        moment_cost = {k: v*self.state_prep_repetition for k, v in moment_cost.items()}
        op_time = self.total_time(moment_cost_dict=moment_cost)
        return rst.CostDict(op_time=op_time, moment_cost=moment_cost, gate_cost=gate_cost)

    def rz_prep_cost(self, op: cirq.GateOperation, **kwargs: object) -> rst.CostDict:
        return self._rz_prep_cost
    
    @property
    def __name__(self) -> str:
        return "BicycleChainSTAR"