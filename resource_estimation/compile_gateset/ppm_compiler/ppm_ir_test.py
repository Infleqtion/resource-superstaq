from __future__ import annotations

import dataclasses

import cirq
import pytest

from resource_estimation.compile_gateset.ppm_compiler import CNOTMergeTag, identify_cnot_merge_groups
from resource_estimation.compile_gateset.ppm_compiler.ppm_conversion import _materialize_schedule
from resource_estimation.compile_gateset.ppm_compiler.ppm_ir import _extract_groups, _FreshNames, _resolve_ppms, _WireMap
from resource_estimation.compile_gateset.ppm_compiler.ppm_scheduling import _plan_schedule


@pytest.mark.parametrize("basis", [cirq.X, cirq.Z])
def test_unscheduled_ppm_is_a_native_cirq_measurement(basis: cirq.Pauli) -> None:
    head, a, b = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(
        (cirq.CNOT(head, q) if basis is cirq.Z else cirq.CNOT(q, head)).with_tags(
            CNOTMergeTag(0, basis)
        )
        for q in (a, b)
    )
    names = _FreshNames(circuit)
    groups = _extract_groups(list(circuit.all_operations()), names)
    group = groups[0]
    ppms = _resolve_ppms(groups, _WireMap(groups))
    ppm = ppms[0]
    observable = cirq.X if basis is cirq.Z else cirq.Z

    assert isinstance(ppm, cirq.GateOperation)
    assert isinstance(ppm.gate, cirq.PauliMeasurementGate)
    assert ppm.qubits == (head, group.output, a, b)
    assert ppm.gate.observable() == cirq.DensePauliString([observable] * 4)
    assert cirq.is_measurement(ppm)
    assert cirq.measurement_key_name(ppm) == group.ppm_key
    renamed = cirq.with_measurement_key_mapping(ppm, {group.ppm_key: "renamed"})
    assert cirq.measurement_key_name(renamed) == "renamed"
    assert cirq.read_json(json_text=cirq.to_json(ppm)) == ppm
    mapped = ppm.with_qubits(*cirq.NamedQubit.range(4, prefix="mapped"))
    assert mapped.gate == ppm.gate
    assert group.members == tuple(enumerate(circuit.all_operations()))
    with pytest.raises(dataclasses.FrozenInstanceError):
        group.head = a  # type: ignore[misc]


def test_repeated_visits_cannot_form_one_ppm() -> None:
    head, participant = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        cirq.CNOT(head, participant).with_tags(CNOTMergeTag(0, cirq.Z)),
        cirq.CNOT(head, participant).with_tags(CNOTMergeTag(0, cirq.Z)),
    )
    names = _FreshNames(circuit)
    groups = _extract_groups(list(circuit.all_operations()), names)
    with pytest.raises(ValueError, match="repeated operands"):
        _resolve_ppms(groups, _WireMap({}))

    with pytest.raises(ValueError, match="repeated operands"):
        _resolve_ppms(groups, _WireMap(groups))


def test_selected_operations_do_not_mutate_source_groups() -> None:
    head, a, b = cirq.LineQubit.range(3)
    circuit = identify_cnot_merge_groups(cirq.Circuit(cirq.CNOT(head, a), cirq.CNOT(head, b)))
    operations = list(circuit.all_operations())
    names = _FreshNames(circuit)
    groups = _extract_groups(operations, names)
    source_groups = groups.copy()
    operations, groups, plan = _plan_schedule(operations, groups)
    before = _materialize_schedule(operations, groups, plan)
    node = next(node for node in plan.nodes if node.kind == "ppm_measure")
    selected = plan.operations[node]

    assert selected.qubits[-1] == b
    assert groups == source_groups
    assert _materialize_schedule(operations, groups, plan) == before
    assert any(op is selected for op in before.all_operations())


@pytest.mark.parametrize("second_basis", [cirq.X, cirq.Z])
def test_scheduler_compares_native_pauli_observables(
    monkeypatch: pytest.MonkeyPatch, second_basis: cirq.Pauli
) -> None:
    head, middle, target = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(
        cirq.CNOT(head, middle).with_tags(CNOTMergeTag(0, cirq.Z)),
        cirq.CNOT(middle, target).with_tags(CNOTMergeTag(1, second_basis)),
    )
    operations = list(circuit.all_operations())
    names = _FreshNames(circuit)
    groups = _extract_groups(operations, names)
    commutes = cirq.commutes
    comparisons = []

    def record(left: cirq.PauliString[cirq.Qid], right: cirq.PauliString[cirq.Qid]) -> bool:
        assert isinstance(left, cirq.PauliString)
        assert isinstance(right, cirq.PauliString)
        comparisons.append((left, right))
        return commutes(left, right)

    monkeypatch.setattr(cirq, "commutes", record)
    operations, groups, plan = _plan_schedule(operations, groups)
    assert comparisons
    assert all(commutes(left, right) == (second_basis is cirq.Z) for left, right in comparisons)
    assert sum(cirq.is_measurement(op) for op in plan.operations.values()) == 2
