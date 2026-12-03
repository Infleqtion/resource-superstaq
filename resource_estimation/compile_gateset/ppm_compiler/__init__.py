from resource_estimation.compile_gateset.ppm_compiler.cnot_merging import (
    CNOTMergeTag,
    identify_cnot_merge_groups,
)
from resource_estimation.compile_gateset.ppm_compiler.input_normalization import (
    separate_qubit_lifetimes,
)
from resource_estimation.compile_gateset.ppm_compiler.metadata import PPMTag
from resource_estimation.compile_gateset.ppm_compiler.resource_state_injection import (
    ResourceStateTag,
    replace_resource_gates,
)

__all__ = [
    "CNOTMergeTag",
    "PPMTag",
    "ResourceStateTag",
    "identify_cnot_merge_groups",
    "replace_resource_gates",
    "separate_qubit_lifetimes",
]
