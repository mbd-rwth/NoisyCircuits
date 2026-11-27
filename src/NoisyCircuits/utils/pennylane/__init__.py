# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This subpackage is the PennyLane simulation backend of NoisyCircuits. It provides PureStateSolver (statevector simulation on lightning.qubit), DensityMatrixSolver (density matrix simulation on default.mixed) and RemoteExecutor (a Ray actor that runs Monte-Carlo Wavefunction trajectories). Unlike the other backends, all classes return probabilities and statevectors in big-endian order (qubit 0 is the most significant bit of the state index) and expect big-endian two-qubit Kraus operators; QuantumCircuit converts the results to its own ordering.
"""
from ._DensityMatrixSolver import DensityMatrixSolver
from ._PureStateSolver import PureStateSolver
from ._ParallelExecutor import RemoteExecutor