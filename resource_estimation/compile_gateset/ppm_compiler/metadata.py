"""Metadata shared by conversion and cleanup; no pass dependencies."""

from __future__ import annotations

import dataclasses

import cirq


@dataclasses.dataclass(frozen=True)
class PPMTag:
    """Metadata for a Pauli product measurement replacing one CNOT merge group.

    ``group_basis`` is the head's native ``cirq.X`` or ``cirq.Z`` basis, not the PPM's
    complementary observable. Clifford cleanup may further conjugate that observable.
    """

    group_id: int
    group_basis: cirq.Pauli
    head_input: cirq.Qid
    head_output: cirq.Qid
    participants: tuple[cirq.Qid, ...]
    measurement_key: str
    head_measurement_key: str

    def __post_init__(self) -> None:
        if self.group_basis not in (cirq.X, cirq.Z):
            raise ValueError("PPM group basis must be cirq.X or cirq.Z")
