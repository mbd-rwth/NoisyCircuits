# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module provides the ability for the QuantumCircuit module to perform a density matrix simulation for a specific quantum circuit when the custom backend is selected. The custom C++ simulator has no density matrix simulation, so this module uses Qiskit Aer (AerSimulator with method="density_matrix") with a Qiskit noise model built from the given Kraus operators. Alternatively, the user can opt to use just this method to perform a density matrix simulation using a custom instruction set with a custom noise model for single qubit and two qubit gates, as long as the gates applied belong to the set of gates pre-defined by the QPU basis gates from the IBM Eagle/Heron QPU architectures. The measurement error is not considered in this module and is only applied from within the QuantumCircuit module. For the full application of noise information from the quantum hardware, it is recommended to run all simulations via the QuantumCircuit module.

Each instruction is a list ``[gate_name, qubits, parameter]``. Single-qubit gates repeat the qubit (``["rx", [0, 0], np.pi]``), two-qubit gates list control and target (``["cz", [0, 1], 0]``), and the parameter is the rotation angle in radians or 0 for gates without a parameter.

Example:
    >>> import numpy as np
    >>> from NoisyCircuits.utils.custom import DensityMatrixSolver
    >>> p = 0.1
    >>> bit_flip = [np.sqrt(1 - p) * np.eye(2), np.sqrt(p) * np.array([[0, 1], [1, 0]])]
    >>> single_qubit_noise = {0: {"rx": bit_flip}, 1: {"rx": bit_flip}}
    >>> two_qubit_noise = {"cz": {(0, 1): [np.eye(4)]}}
    >>> instruction_list = [["rx", [0, 0], np.pi], ["cz", [0, 1], 0]]
    >>> solver = DensityMatrixSolver(num_qubits=2, single_qubit_noise=single_qubit_noise, two_qubit_noise=two_qubit_noise, instruction_list=instruction_list, num_cores=1)
    >>> np.round(solver.solve(qubits=[0, 1]), 6)
    array([0.1, 0.9, 0. , 0. ])
    >>> np.round(solver.solve(qubits=[0]), 6)
    array([0.1, 0.9])

The output of `solve(qubits=[0, 1])` is in little-endian order (index 1 means qubit 0 in state 1 and qubit 1 in state 0).

This module contains only one class `DensityMatrixSolver` which has only one callable function `solve(qubits)` whose argument is the list of qubits to be measured.
"""

from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, kraus_error
from qiskit_aer.library import SaveDensityMatrix
from qiskit.quantum_info import partial_trace
import numpy as np


class DensityMatrixSolver:
    """
    Class to solve quantum circuits using density matrices. Assumes that the circuit is defined with the qubit map already implemented.
    """
    def __init__(self,
                 num_qubits:int,
                 single_qubit_noise:dict,
                 two_qubit_noise:dict,
                 instruction_list:list,
                 num_cores:int
                )->None:
        """
        Initializes the DensityMatrixSolver and builds the Qiskit Aer noise model.

        Parameters
        ----------
        num_qubits : int
            Number of qubits in the circuit.
        single_qubit_noise : dict
            Noise instructions for single qubit gates, ``{qubit: {gate_name: [2x2 Kraus operators]}}``.
        two_qubit_noise : dict
            Noise instructions for two qubit gates, ``{gate_name: {(q1, q2): [4x4 Kraus operators]}}``. The Kraus operators are little-endian: ``q1`` is the least significant bit of the matrix index.
        instruction_list : list
            List of instructions to be executed on the circuit.
        num_cores : int
            Number of threads for the Aer simulator (passed as ``max_parallel_threads``).

        Notes
        -----
        Each (gate, qubits) entry is added to the noise model with ``NoiseModel.add_quantum_error``; gates without an entry are simulated without noise.
        """
        self.num_qubits = num_qubits
        self.instruction_list = instruction_list
        self.num_cores = num_cores
        self.noise = NoiseModel()
        for qubit in single_qubit_noise:
            for gate in single_qubit_noise[qubit]:
                error = kraus_error(single_qubit_noise[qubit][gate])
                self.noise.add_quantum_error(error, gate, [qubit])
        for gate in two_qubit_noise:
            for qubit_pair in two_qubit_noise[gate]:
                error = kraus_error(two_qubit_noise[gate][qubit_pair])
                self.noise.add_quantum_error(error, gate, list(qubit_pair))
    
    def solve(self,
              qubits:list[int]
            )->np.ndarray[np.float64]:
        """
        Solves the quantum circuit using density matrix simulation and returns the probabilities of measuring the specified qubits in the computational basis.

        Parameters
        ----------
        qubits : list[int]
            List of qubits to be measured. All other qubits are traced out.

        Returns
        -------
        np.ndarray[np.float64]
            Joint probability distribution of the measured qubits (2^len(qubits) entries) in little-endian order over the measured qubits sorted in ascending order: the lowest measured qubit is the least significant bit. The order of the entries in `qubits` does not change the output.
        """
        circuit = QuantumCircuit(self.num_qubits)
        trace_qubits = [i for i in range(self.num_qubits) if i not in qubits]
        instruction_map = {
            "x" : lambda q, p: circuit.x(q[0]),
            "sx" : lambda q, p: circuit.sx(q[0]),
            "rz" : lambda q, p: circuit.rz(p, q[0]),
            "rx" : lambda q, p: circuit.rx(p, q[0]),
            "ecr" : lambda q, p: circuit.ecr(q[0], q[1]),
            "cz" : lambda q, p: circuit.cz(q[0], q[1]),
            "rzz" : lambda q, p: circuit.rzz(p, q[0], q[1]),
            "unitary" : lambda p, q: circuit.unitary(p, q)
        }
        for entry in self.instruction_list:
            gate_name = entry[0]
            qubit_index = entry[1]
            parameter = entry[2]
            instruction_map[gate_name](qubit_index, parameter)
        sim = AerSimulator(noise_model = self.noise, method = "density_matrix")
        sim.set_options(max_parallel_threads = self.num_cores)
        circuit.append(SaveDensityMatrix(self.num_qubits), circuit.qubits)
        res = sim.run(circuit).result()
        if len(trace_qubits) == 0:
            probs = np.diag(np.asarray(res.data()["density_matrix"])).real
            return np.require(probs, dtype=np.float64, requirements=["C"])
        probs = np.diag(np.asarray(partial_trace(res.data()["density_matrix"], trace_qubits), order="C")).real
        return np.require(probs, dtype=np.float64, requirements=["C"])