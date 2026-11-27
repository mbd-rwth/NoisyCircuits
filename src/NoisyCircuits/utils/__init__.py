# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
Utilities used by QuantumCircuit, QuantumCircuitMPI and RunOnHardware: noise model construction, qubit layout optimisation, gate decompositions and basis gate sets, OpenQASM import, solver loading and numerical helper functions.

Re-exported here:

- ``BuildModel`` (BuildQubitGateModel), ``CreateNoiseModel`` and ``GetNoiseModel`` (CreateNoiseModel).
- ``load_solver`` (solvers).
- ``compute_marginal_probs``, ``convert_matrix_to_little_endian``, ``compute_trajectory_probs_single``, ``compute_trajectory_probs_two_q``, ``update_state_inplace_1q``, ``update_state_inplace_2q``, ``convert_state_endianess`` and ``apply_readout_error`` (HelperFunctions).
- ``Parser`` (OpenQasmParser).
- ``basis_gate_set`` (GateSet). ``use_basis_gate_set`` and ``get_map`` are not re-exported; import them from ``NoisyCircuits.utils.GateSet``.
- ``INTERACTIONS``, ``QubitLayoutOptimizer``, ``remove_couplers``, ``select_and_relabel`` and ``connected_components`` (QubitOptimizer).

The gate decomposition classes are in the modules Decomposition, HeronDecomposition and EagleDecomposition, the SWAP routing in SwapSequence.
"""

from .BuildQubitGateModel import BuildModel
from .solvers import load_solver
from .HelperFunctions import compute_marginal_probs, convert_matrix_to_little_endian, compute_trajectory_probs_single, compute_trajectory_probs_two_q, update_state_inplace_1q, update_state_inplace_2q, convert_state_endianess, apply_readout_error
from .CreateNoiseModel import CreateNoiseModel, GetNoiseModel
from .OpenQasmParser import Parser
from .GateSet import basis_gate_set
from .QubitOptimizer import *