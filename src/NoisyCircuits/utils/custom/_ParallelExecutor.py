# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module is responsible for running the MCWF simulations in parallel for noisy quantum circuit simulations using the custom C++ simulation backend. It is not meant to be called independently by a user but instead to be used as a helper module within the QuantumCircuit module to perform MCWF trajectory simulations in a shared memory environment. Distributed memory (MPI) runs are handled by the QuantumCircuitMPI module, not by this module.

The class RemoteExecutor calls the C++ simulation backend, which distributes the trajectories over OpenMP threads. The threads are split into groups and each group evolves one trajectory at a time; the group size is chosen from the L3 cache size, the number of qubits and the number of threads, so a trajectory can run on one or on several threads. Unlike the case with pennylane/qiskit/qulacs solvers, this does not use Ray. The class name is unchanged from the other backends in order to maintain a consistent interface for the QuantumCircuit module.
"""
import numpy as np
import simulator


class RemoteExecutor:
    """
    Wrapper to the module that performs the parallel execution of the quantum circuit according to the Monte-Carlo Wavefunction method.
    """
    def __init__(self,
                 num_qubits:int,
                 single_qubit_noise:dict,
                 two_qubit_noise:dict,
                 num_cores:int=2)->None:
        """
        Constructor for the RemoteExecutor class.

        Parameters
        ----------
        num_qubits : int
            Number of qubits in the quantum circuit.
        single_qubit_noise : dict
            Single qubit noise operators, ``{qubit: {gate_name: [2x2 Kraus operators]}}``. The C++ code stores the entries by position, so the keys must be the qubits 0 to num_qubits-1 inserted in ascending order.
        two_qubit_noise : dict
            Two qubit noise operators, ``{gate_name: {(q1, q2): [4x4 Kraus operators]}}``. The Kraus operators are little-endian: ``q1`` is the least significant bit of the matrix index.
        num_cores : int
            Number of OpenMP threads to use for parallel execution. Defaults to 2.

        Notes
        -----
        Every gate in the instruction list except "unitary" must have noise operators for its qubit (single qubit gates) or its ordered qubit pair (two qubit gates).
        """
        self.num_qubits = num_qubits
        self.single_qubit_noise = single_qubit_noise
        self.two_qubit_noise = two_qubit_noise
        self.num_cores = num_cores

    def run(self,
            num_trajectories:int,
            instruction_list:list[list[str, list[int], float]],
            seed_offset:int=0
            )->np.ndarray[np.float64]:
        """
        Method that calls the C++ simulation backend (``simulator.simulate_circuit``) to run all trajectories.

        Parameters
        ----------
        num_trajectories : int
            Total number of trajectories to simulate.
        instruction_list : list[list[str, list[int], float]]
            List of instructions ``[gate_name, qubits, parameter]`` to build the quantum circuit; single qubit gates repeat the qubit (``["rx", [0, 0], 3.14159]``) and gates without a parameter use 0 (``["cz", [0, 1], 0]``).
        seed_offset : int
            Offset value added to each seed such that a trajectories used seed is base_seed + offset + t (Defaults to 0)

        Returns
        -------
        np.ndarray[np.float64]
            Probabilities of all 2^n basis states averaged over all trajectories, in little-endian order (qubit 0 is the least significant bit of the state index).
        """
        output_array = np.zeros(1 << self.num_qubits, dtype=np.complex128)
        simulator.simulate_circuit(instruction_list, output_array, self.single_qubit_noise, self.two_qubit_noise, self.num_qubits, True, num_trajectories, False, self.num_cores, seed_offset)
        return output_array.astype(np.float64)