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
from math import pi

import cirq
import numpy as np
import pytest

import resource_superstaq.ftqc.logical_code_primitives as lcp


def test_merge() -> None:
    merge_gate = lcp.Merge(2, smooth=True)
    assert merge_gate.smooth
    assert merge_gate.num_qubits() == 2
    assert str(merge_gate) == "MERGE"

    merge_gate = lcp.Merge(2, smooth=False)
    assert not merge_gate.smooth
    assert merge_gate.num_qubits() == 2
    assert str(merge_gate) == "MERGE"


def test_split() -> None:
    partitions = [1, 2, 3, 4]
    split_gate = lcp.Split(partitions=partitions, smooth=True)
    assert split_gate.smooth
    assert split_gate.num_qubits() == 10
    assert str(split_gate) == "SPLIT"
    assert split_gate.partitions == partitions

    split_gate = lcp.Split(partitions=partitions, smooth=False)
    assert not split_gate.smooth
    assert split_gate.num_qubits() == 10
    assert str(split_gate) == "SPLIT"
    assert split_gate.partitions == partitions


def test_syndrome_extract() -> None:
    for i in [1, 2, 3, 4]:
        extraction_gate = lcp.SyndromeExtract(i, i * 2)
        assert extraction_gate.num_qubits() == i
        assert extraction_gate.rounds == i * 2
        assert str(extraction_gate) == f"SE({i * 2})"


def test_error_correct() -> None:
    error_correction_gate = lcp.ErrorCorrect(1)
    assert str(error_correction_gate) == "ERROR CORRECT"


def test_cultivate() -> None:
    theta = pi / 2
    cultivation_gate = lcp.Cultivate(theta=theta)
    assert cultivation_gate.theta == theta
    assert str(cultivation_gate) == "CULT(1.571)"


def test_distil() -> None:
    gate = lcp.Distil("T")
    assert str(gate) == "DISTIL(T)"
    gate = lcp.Distil("CCZ")
    assert str(gate) == "DISTIL(CCZ)"
    with pytest.raises(ValueError, match="Invalid resource"):
        # Checking an invalid resource necessitates ignoring the Literals in the argument
        _ = lcp.Distil("Toffoli")  # type: ignore[arg-type]


def test_resource_correct() -> None:
    gate = lcp.ResourceCorrection("T")
    assert str(gate) == "ResourceCorrection(T)"
    gate = lcp.ResourceCorrection("CCZ")
    assert str(gate) == "ResourceCorrection(CCZ)"
    # Checking an invalid resource necessitates ignoring the Literals in the argument
    with pytest.raises(ValueError, match="Invalid resource"):
        _ = lcp.ResourceCorrection("Toffoli")  # type: ignore[arg-type]
    assert lcp.ResourceCorrection("T").resource == "T"
    assert repr(lcp.ResourceCorrection("T")) == "lcp.ResourceCorrection(T)"


def test_rotated_code_patch() -> None:
    with pytest.raises(AssertionError, match="CodePatches must be odd distance"):
        lcp.RotatedCodePatch(4)

    d = 3
    patch = lcp.RotatedCodePatch(d)
    assert patch.d == 3
    assert patch.rows == patch.cols == 5
    assert patch.num_physical_qubits == 17
    assert patch.num_data_qubits == 9
    assert patch.num_measure_qubits == 8
    assert patch.num_z_stabs(full=True) == 2
    assert patch.num_z_stabs(full=False) == 2
    assert patch.num_x_stabs(full=True) == 2
    assert patch.num_x_stabs(full=False) == 2
    assert patch.total_z_syndrome_cnots() == 12
    assert patch.total_x_syndrome_cnots() == 12

    d = 5
    patch = lcp.RotatedCodePatch(d)
    assert patch.d == 5
    assert patch.rows == patch.cols == 9
    assert patch.num_physical_qubits == 49
    assert patch.num_data_qubits == 25
    assert patch.num_measure_qubits == 24
    assert patch.num_z_stabs(full=True) == 8
    assert patch.num_z_stabs(full=False) == 4
    assert patch.num_x_stabs(full=True) == 8
    assert patch.num_x_stabs(full=False) == 4
    assert patch.total_z_syndrome_cnots() == 40
    assert patch.total_x_syndrome_cnots() == 40

    d = 7
    patch = lcp.RotatedCodePatch(d)
    assert patch.d == 7
    assert patch.rows == patch.cols == 13
    assert patch.num_physical_qubits == 97
    assert patch.num_data_qubits == 49
    assert patch.num_measure_qubits == 48
    assert patch.num_z_stabs(full=True) == 18
    assert patch.num_z_stabs(full=False) == 6
    assert patch.num_x_stabs(full=True) == 18
    assert patch.num_x_stabs(full=False) == 6
    assert patch.total_z_syndrome_cnots() == 84
    assert patch.total_x_syndrome_cnots() == 84


def test_buffer() -> None:
    d = 7
    smooth_buff = lcp.BufferCodePatch(d=d, smooth=True)
    rough_buff = lcp.BufferCodePatch(d=d, smooth=False)

    np.testing.assert_array_equal(
        [
            smooth_buff.num_z_stabs(full=True),
            smooth_buff.num_x_stabs(full=True),
            rough_buff.num_z_stabs(full=True),
            rough_buff.num_x_stabs(full=True),
        ],
        6,
    )
    np.testing.assert_array_equal(
        [
            smooth_buff.num_x_stabs(full=False),
            rough_buff.num_z_stabs(full=False),
        ],
        2,
    )
    np.testing.assert_array_equal(
        [
            smooth_buff.num_z_stabs(full=False),
            rough_buff.num_x_stabs(full=False),
        ],
        0,
    )


def test_intermediate_patch() -> None:
    d = 7
    smooth_inter = lcp.IntermediatePatch(d=d, smooth=True)
    rough_inter = lcp.IntermediatePatch(d=d, smooth=False)
    np.testing.assert_array_equal(
        [
            smooth_inter.num_z_stabs(full=True),
            smooth_inter.num_x_stabs(full=True),
            rough_inter.num_z_stabs(full=True),
            rough_inter.num_x_stabs(full=True),
        ],
        18,
    )
    np.testing.assert_array_equal(
        [
            smooth_inter.num_x_stabs(full=False),
            rough_inter.num_z_stabs(full=False),
        ],
        6,
    )
    np.testing.assert_array_equal(
        [
            smooth_inter.num_z_stabs(full=False),
            rough_inter.num_x_stabs(full=False),
        ],
        0,
    )


def test_endpoint_patch() -> None:
    d = 7
    smooth_end = lcp.EndpointPatch(d=d, smooth=True)
    rough_end = lcp.EndpointPatch(d=d, smooth=False)
    np.testing.assert_array_equal(
        [
            smooth_end.num_z_stabs(full=True),
            smooth_end.num_x_stabs(full=True),
            rough_end.num_z_stabs(full=True),
            rough_end.num_x_stabs(full=True),
        ],
        18,
    )
    np.testing.assert_array_equal(
        [
            smooth_end.num_x_stabs(full=False),
            rough_end.num_z_stabs(full=False),
        ],
        6,
    )
    np.testing.assert_array_equal(
        [
            smooth_end.num_z_stabs(full=False),
            rough_end.num_x_stabs(full=False),
        ],
        3,
    )


def test_serialization() -> None:
    qubit_a, qubit_b = cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)
    qubit_c, qubit_d = cirq.GridQubit(1, 0), cirq.GridQubit(1, 1)
    factory_block = cirq.LineQubit.range(31)
    circuit = cirq.Circuit(
        [
            lcp.Merge(2, True).on(qubit_a, qubit_b),
            lcp.Split([1, 1], True).on(qubit_a, qubit_b),
            lcp.SyndromeExtract(1, 1).on(qubit_a),
            lcp.ErrorCorrect(1).on(qubit_b),
            lcp.Cultivate(1.0).on(qubit_a),
            lcp.Distil("T").on(*factory_block),
            lcp.Distil("CCZ").on(*factory_block[:23]),
            lcp.ResourceCorrection("T").on(qubit_a),
            lcp.ResourceCorrection("CCZ").on(qubit_a, qubit_b, cirq.GridQubit(0, 2)),
            lcp.BlockCNOT(2).on(qubit_a, qubit_b, qubit_c, qubit_d),
            lcp.BlockH(4).on(qubit_a, qubit_b, qubit_c, qubit_d),
            lcp.BlockS(4).on(qubit_a, qubit_b, qubit_c, qubit_d),
            lcp.BlockSyndromeExtract(4).on(qubit_a, qubit_b, qubit_c, qubit_d),
            lcp.BlockMeasure(4).on(qubit_a, qubit_b, qubit_c, qubit_d),
            lcp.BlockReset(2).on(qubit_a, qubit_d),
            lcp.BlockRzPrep(2, [0.1, 0.2]).on(qubit_a, qubit_b),
        ]
    )
    json_str = cirq.to_json(circuit)
    new_circuit = cirq.read_json(
        json_text=json_str,
        resolvers=[lcp.custom_resolver, *cirq.DEFAULT_RESOLVERS],
    )
    cirq.testing.assert_json_roundtrip_works(
        circuit,
        resolvers=[lcp.custom_resolver, *cirq.DEFAULT_RESOLVERS],
    )

    circuit = cirq.Circuit(
        [
            lcp.Merge(2, True).on(qubit_a, qubit_b),
            lcp.Split([1, 1], True).on(qubit_a, qubit_b),
            lcp.SyndromeExtract(1, 1).on(qubit_a),
            lcp.ErrorCorrect(1).on(qubit_b),
            lcp.Distil("T").on(*factory_block),
            lcp.Distil("CCZ").on(*factory_block[:23]),
        ],
    )
    json_str = cirq.to_json(circuit)
    new_circuit = cirq.read_json(
        json_text=json_str,
        resolvers=[lcp.custom_resolver, *cirq.DEFAULT_RESOLVERS],
    )
    assert new_circuit == circuit
    cirq.testing.assert_json_roundtrip_works(
        circuit,
        resolvers=[lcp.custom_resolver, *cirq.DEFAULT_RESOLVERS],
    )


def test_repr() -> None:
    qa, qb = cirq.LineQubit.range(2)
    factory_block = cirq.LineQubit.range(31)
    merge = lcp.Merge(2, smooth=False).on(qa, qb)
    assert (
        repr(merge)
        == "lcp.Merge(num_qubits=2, smooth=False).on(cirq.LineQubit(0), cirq.LineQubit(1))"
    )

    split = lcp.Split([1, 1], smooth=False).on(qa, qb)
    assert (
        repr(split)
        == "lcp.Split(partitions=[1, 1], smooth=False).on(cirq.LineQubit(0), cirq.LineQubit(1))"
    )

    se = lcp.SyndromeExtract(1, 5).on(qa)
    assert repr(se) == "lcp.SyndromeExtract(num_qubits=1, rounds=5).on(cirq.LineQubit(0))"

    ec = lcp.ErrorCorrect(1).on(qa)
    assert repr(ec) == "lcp.ErrorCorrect(num_qubits=1).on(cirq.LineQubit(0))"

    cult = lcp.Cultivate(7).on(qa)
    assert repr(cult) == "lcp.Cultivate(theta=7).on(cirq.LineQubit(0))"

    dist_t = lcp.Distil("T").on(*factory_block)
    assert (
        repr(dist_t)
        == "lcp.Distil(T)(cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2), cirq.LineQubit(3), cirq.LineQubit(4), cirq.LineQubit(5), cirq.LineQubit(6), cirq.LineQubit(7), cirq.LineQubit(8), cirq.LineQubit(9), cirq.LineQubit(10), cirq.LineQubit(11), cirq.LineQubit(12), cirq.LineQubit(13), cirq.LineQubit(14), cirq.LineQubit(15), cirq.LineQubit(16), cirq.LineQubit(17), cirq.LineQubit(18), cirq.LineQubit(19), cirq.LineQubit(20), cirq.LineQubit(21), cirq.LineQubit(22), cirq.LineQubit(23), cirq.LineQubit(24), cirq.LineQubit(25), cirq.LineQubit(26), cirq.LineQubit(27), cirq.LineQubit(28), cirq.LineQubit(29), cirq.LineQubit(30))"
    )

    dist_ccz = lcp.Distil("CCZ").on(*factory_block[:23])
    assert (
        repr(dist_ccz)
        == "lcp.Distil(CCZ)(cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2), cirq.LineQubit(3), cirq.LineQubit(4), cirq.LineQubit(5), cirq.LineQubit(6), cirq.LineQubit(7), cirq.LineQubit(8), cirq.LineQubit(9), cirq.LineQubit(10), cirq.LineQubit(11), cirq.LineQubit(12), cirq.LineQubit(13), cirq.LineQubit(14), cirq.LineQubit(15), cirq.LineQubit(16), cirq.LineQubit(17), cirq.LineQubit(18), cirq.LineQubit(19), cirq.LineQubit(20), cirq.LineQubit(21), cirq.LineQubit(22))"
    )

    block_of_ten = factory_block[:10]
    block_cnot = lcp.BlockCNOT(5).on(*block_of_ten)
    assert (
        repr(block_cnot)
        == "lcp.BlockCNOT(num_logical_qubits=5).on(cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2), cirq.LineQubit(3), cirq.LineQubit(4), cirq.LineQubit(5), cirq.LineQubit(6), cirq.LineQubit(7), cirq.LineQubit(8), cirq.LineQubit(9))"
    )

    block_h = lcp.BlockH(10).on(*block_of_ten)
    assert (
        repr(block_h)
        == "lcp.BlockH(num_logical_qubits=10).on(cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2), cirq.LineQubit(3), cirq.LineQubit(4), cirq.LineQubit(5), cirq.LineQubit(6), cirq.LineQubit(7), cirq.LineQubit(8), cirq.LineQubit(9))"
    )

    block_s = lcp.BlockS(10).on(*block_of_ten)
    assert (
        repr(block_s)
        == "lcp.BlockS(num_logical_qubits=10).on(cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2), cirq.LineQubit(3), cirq.LineQubit(4), cirq.LineQubit(5), cirq.LineQubit(6), cirq.LineQubit(7), cirq.LineQubit(8), cirq.LineQubit(9))"
    )

    block_se = lcp.BlockSyndromeExtract(10).on(*block_of_ten)
    assert (
        repr(block_se)
        == "lcp.BlockSyndromeExtract(num_logical_qubits=10).on(cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2), cirq.LineQubit(3), cirq.LineQubit(4), cirq.LineQubit(5), cirq.LineQubit(6), cirq.LineQubit(7), cirq.LineQubit(8), cirq.LineQubit(9))"
    )

    block_measure = lcp.BlockMeasure(10, basis="X").on(*block_of_ten)
    assert (
        repr(block_measure)
        == "lcp.BlockMeasure(num_logical_qubits=10, basis='X').on(cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2), cirq.LineQubit(3), cirq.LineQubit(4), cirq.LineQubit(5), cirq.LineQubit(6), cirq.LineQubit(7), cirq.LineQubit(8), cirq.LineQubit(9))"
    )

    block_reset = lcp.BlockReset(10).on(*block_of_ten)
    assert (
        repr(block_reset)
        == "lcp.BlockReset(num_logical_qubits=10).on(cirq.LineQubit(0), cirq.LineQubit(1), cirq.LineQubit(2), cirq.LineQubit(3), cirq.LineQubit(4), cirq.LineQubit(5), cirq.LineQubit(6), cirq.LineQubit(7), cirq.LineQubit(8), cirq.LineQubit(9))"
    )

    block_rz_prep = lcp.BlockRzPrep(2, [0.1, 0.2]).on(qa, qb)
    assert (
        repr(block_rz_prep)
        == "lcp.BlockRzPrep(num_logical_qubits=2, thetas=(0.1, 0.2)).on(cirq.LineQubit(0), cirq.LineQubit(1))"
    )


def test_patch_eq_and_hash() -> None:
    patch1 = lcp.RotatedCodePatch(3)
    patch2 = lcp.RotatedCodePatch(5)
    assert patch1 != patch2
    assert hash(patch1) == 3
    assert hash(patch2) == 5

    patch3 = lcp.BufferCodePatch(3, smooth=True)
    patch4 = lcp.BufferCodePatch(3, smooth=False)
    assert patch3 != patch4

    patch5 = lcp.IntermediatePatch(3, smooth=True)
    patch6 = lcp.IntermediatePatch(5, smooth=False)

    patch7 = lcp.EndpointPatch(3, smooth=True)
    patch8 = lcp.EndpointPatch(5, smooth=False)

    assert patch3 != patch4
    assert patch5 != patch6
    assert patch7 != patch8

    assert patch1 != patch3


def test_block_primitives() -> None:
    assert cirq.num_qubits(lcp.BlockCNOT(8)) == 16
    assert cirq.num_qubits(lcp.BlockH(8)) == 8
    assert cirq.num_qubits(lcp.BlockS(8)) == 8

    assert lcp.BlockH(8) == lcp.BlockH(8)
    assert lcp.BlockH(8) != lcp.BlockH(4)
    assert lcp.BlockH(8) != lcp.BlockS(8)

    assert hash(lcp.BlockH(8)) == hash(lcp.BlockH(8))
    assert lcp.BlockMeasure(8, "X") != lcp.BlockMeasure(8, "Z")
    assert cirq.is_measurement(lcp.BlockMeasure(8))

    assert cirq.num_qubits(lcp.BlockReset(8)) == 8
    assert cirq.num_qubits(lcp.BlockMeasure(8)) == 8
    assert cirq.num_qubits(lcp.BlockSyndromeExtract(8)) == 8
    assert cirq.num_qubits(lcp.BlockRzPrep(2, [0.1, 0.2])) == 2

    assert lcp.BlockRzPrep(2, [0.1, 0.2]) == lcp.BlockRzPrep(2, [0.1, 0.2])
    assert lcp.BlockRzPrep(2, [0.1, 0.2]) != lcp.BlockRzPrep(2, [0.2, 0.1])

    with pytest.raises(ValueError, match="Block size must be positive"):
        lcp.BlockH(0)

    with pytest.raises(ValueError, match="Must have theta"):
        lcp.BlockRzPrep(2, [0.1])

    with pytest.raises(ValueError, match="Invalid measurement basis"):
        lcp.BlockMeasure(2, "Y")  # type: ignore[arg-type]

    assert str(lcp.BlockH(8)) == "BlockH"
    assert str(lcp.BlockMeasure(8, "X")) == "BlockMeasure(8, X)"
    assert str(lcp.BlockRzPrep(2, [0.1, 0.2])) == "BlockRzPrep(2, (0.1, 0.2))"
