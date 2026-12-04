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
"""Equality checking procedure for supported Cirq Cliffords with resource preparations, not a full decision procedure"""

from __future__ import annotations

import cirq

from resource_estimation.compile_gateset.ppm_compiler.metadata import PPMTag

from .resources import NotCertifiedError, extract_resources
from .stabilizers import channel_mixtures_equal
from .tableau_channels import channel_mixture


def cliffords_equal(
    left: cirq.AbstractCircuit,
    right: cirq.AbstractCircuit,
) -> bool:
    """Check whether two circuits implement the same logical quantum channel.

    The comparison supports Clifford gates, initial resets, Pauli-product
    measurements, and single-qubit Z readouts without readout noise. Measurement
    records can drive single-qubit Pauli, S, or S-dagger corrections through
    affine classical conditions. The comparison traces out the records.

    Compiler PPMTag preparations move a logical head onto a fresh wire.
    Inputs and outputs are ordered by the original logical qubits, following
    replacement chains to find the physical output for each head.

    For resource preparations declared with ResourceStateTag, the verifier
    compares the preparation descriptors and treats the resource qubits as
    additional inputs when comparing the remaining channels.

    Args:
        left: The first circuit to compare.
        right: The second circuit to compare.

    Returns:
        True if the verifier certifies equality. False if the channels differ
        and neither circuit has tagged resource preparations.

    Raises:
        NonCliffordError: A circuit contains a non-Clifford data gate.
        NotCertifiedError: Resource preparation descriptors differ, or the
            channels differ when resource qubits are treated as inputs. The
            circuits may still agree for the supplied resource states.
        ValueError: Logical input or output counts differ, a resource marker
            is invalid, or a circuit uses an unsupported operation or condition.
    """
    # Pull out resource preparations so we can do clifford simulation on the remainder for left and right circuits
    left, left_resources = extract_resources(left)
    right, right_resources = extract_resources(right)

    # Union of qubits, including wires present on only one side.
    common = tuple(cirq.QubitOrder.DEFAULT.order_for(left.all_qubits() | right.all_qubits()))

    # Give the boundaries for the left and right circuits, as well as an indicator that is True when boundaries exclude circuit qubits e.g. resets/measurements are initial/terminal.
    left_in, left_out, left_marked = _infer_boundaries(left)
    right_in, right_out, right_marked = _infer_boundaries(right)

    if not left_marked and not right_marked and not left_resources and not right_resources:
        left_in = left_out = right_in = right_out = common

    # Collections of marked resource qubits
    left_resource_qubits = tuple(q for group in left_resources for q in group.qubits)
    right_resource_qubits = tuple(q for group in right_resources for q in group.qubits)

    # Logical inputs, excluding prepared ancillas and resource inputs.
    left_in = tuple(q for q in left_in if q not in left_resource_qubits)
    right_in = tuple(q for q in right_in if q not in right_resource_qubits)

    if len(left_in) != len(right_in) or len(left_out) != len(right_out):
        raise ValueError("Both circuits must have the same logical input and output counts")

    # Validate both Clifford remainders before reporting any resource mismatch.
    left_channel = channel_mixture(left, left_in + left_resource_qubits, left_out)
    right_channel = channel_mixture(right, right_in + right_resource_qubits, right_out)

    # Check that whole resource preparations match, including ordered leg bases
    if tuple(group.state for group in left_resources) != tuple(
        group.state for group in right_resources
    ):
        raise NotCertifiedError("Not certified: resource-state preparations do not match")
    equal = channel_mixtures_equal(left_channel, right_channel)
    if not equal and (left_resources or right_resources):
        raise NotCertifiedError(
            "Not certified: open-resource channels differ. Supplied resource states may still make them equal"
        )
    return equal


def _consumed(last: cirq.Operation) -> bool:
    return isinstance(last.untagged.gate, cirq.MeasurementGate) or (
        isinstance(last.untagged.gate, cirq.PauliMeasurementGate) and cirq.num_qubits(last) == 1
    )


def _collect_wire_uses(
    circuit: cirq.AbstractCircuit,
) -> tuple[dict[cirq.Qid, cirq.Operation], dict[cirq.Qid, cirq.Operation], dict[cirq.Qid, cirq.Qid]]:
    """Collect first and last operations per wire and the head replacements declared by PPM tags."""
    first: dict[cirq.Qid, cirq.Operation] = {}
    last: dict[cirq.Qid, cirq.Operation] = {}
    successors: dict[cirq.Qid, cirq.Qid] = {}
    replacements: set[cirq.Qid] = set()
    for operation in circuit.all_operations():
        for tag in operation.tags:
            if isinstance(tag, PPMTag):
                if operation.qubits != (tag.head_output,) or tag.head_output in first:
                    raise ValueError("A PPM initialization must be the first use of its output")
                if tag.head_input in successors or tag.head_output in replacements:
                    raise ValueError("PPM head replacements must form disjoint chains")
                successors[tag.head_input] = tag.head_output
                replacements.add(tag.head_output)
        for q in operation.qubits:
            first.setdefault(q, operation)
            last[q] = operation

    return first, last, successors


def _logical_outputs(
    roots: tuple[cirq.Qid, ...],
    successors: dict[cirq.Qid, cirq.Qid],
    last: dict[cirq.Qid, cirq.Operation],
) -> tuple[cirq.Qid, ...]:
    """Follow disjoint replacement chains in logical order and retain their live endpoints."""
    outputs = []
    traversed = 0
    for wire in roots:
        while wire in successors:
            if not _consumed(last[wire]):
                raise ValueError("A replaced PPM head must end in a readout")
            wire = successors[wire]
            traversed += 1
        if not _consumed(last[wire]):
            outputs.append(wire)
    if traversed != len(successors):
        raise ValueError("PPM replacement chain has a cycle or a missing head input")
    return tuple(outputs)


def _infer_boundaries(
    circuit: cirq.AbstractCircuit,
) -> tuple[tuple[cirq.Qid, ...], tuple[cirq.Qid, ...], bool]:
    """Return physical input and output wires in their original logical qubit order."""
    first, last, successors = _collect_wire_uses(circuit)
    roots = cirq.QubitOrder.DEFAULT.order_for(first.keys() - successors.values())
    inputs = tuple(q for q in roots if not isinstance(first[q].untagged.gate, cirq.ResetChannel))
    outputs = _logical_outputs(roots, successors, last)
    return inputs, outputs, len(inputs) != len(first) or len(outputs) != len(first)
