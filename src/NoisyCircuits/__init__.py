# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
NoisyCircuits: simulation of quantum circuits with noise models built from QPU calibration data.

The package exports:

- :class:`~NoisyCircuits.QuantumCircuit.QuantumCircuit`: shared-memory simulation (Monte-Carlo wavefunction, density matrix and noiseless pure state).
- :class:`~NoisyCircuits.QuantumCircuitMPI.QuantumCircuitMPI`: Monte-Carlo wavefunction simulation distributed over MPI ranks.
- :class:`~NoisyCircuits.RunOnHardware.RunOnHardware`: execution of the same circuits on IBM Quantum hardware.

Noise models, gate decompositions and helper functions are in :mod:`NoisyCircuits.utils`.

Note that ``import NoisyCircuits`` imports QuantumCircuitMPI eagerly, which imports the compiled MPI extension module ``simulator_mpi``. The package import therefore fails if ``simulator_mpi`` has not been built or cannot load its MPI library.
"""

# init.py file for library
from .QuantumCircuit import QuantumCircuit
from .RunOnHardware import RunOnHardware
from .QuantumCircuitMPI import QuantumCircuitMPI