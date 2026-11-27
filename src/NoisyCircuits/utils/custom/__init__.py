# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This subpackage is the custom C++ simulation backend of NoisyCircuits. PureStateSolver and RemoteExecutor call the compiled `simulator` extension (statevector simulation and OpenMP-parallel Monte-Carlo Wavefunction trajectories). DensityMatrixSolver uses Qiskit Aer, since the C++ code has no density matrix simulation. All classes return probabilities in little-endian order (qubit 0 is the least significant bit of the state index).
"""
from ._PureStateSolver import PureStateSolver
from ._ParallelExecutor import RemoteExecutor
from ._DensityMatrixSolver import DensityMatrixSolver