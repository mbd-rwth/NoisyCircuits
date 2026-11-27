# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module provides the ability for the QuantumCircuit module to perform a density matrix simulation for a specific quantum circuit using Qulacs as a quantum circuit simulation backend. Alternatively, the user can opt to use just this method to perform a density matrix simulation using a custom instruction set with a custom noise model for single qubit and two qubit gates, as long as the gates applied belong to the set of gates pre-defined by the QPU basis gates from the IBM Eagle/Heron QPU architectures. The measurement error is not considered in this module and is only applied from within the QuantumCircuit module. For the full application of noise information from the quantum hardware, it is recommended to run all simulations via the QuantumCircuit module.

Each instruction is a list ``[gate_name, qubits, parameter]``. Single-qubit gates repeat the qubit (``["rx", [0, 0], np.pi]``), two-qubit gates list control and target (``["cz", [0, 1], 0]``), and the parameter is the rotation angle in radians or 0 for gates without a parameter.

Example:
    >>> import numpy as np
    >>> from NoisyCircuits.utils.qulacs import DensityMatrixSolver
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

from qulacs import QuantumCircuit, DensityMatrix
from qulacs import gate
import os
import numpy as np
from qulacs.state import partial_trace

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
        Initializes the DensityMatrixSolver with the given parameters.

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
            Number of threads requested for the simulation. The value is only written to the QULACS_NUM_THREADS environment variable; it is not passed to Qulacs directly.

        Notes
        -----
        Every gate in the instruction list except "unitary" must have noise operators for its qubit (single qubit gates) or its ordered qubit pair (two qubit gates); otherwise `solve` raises a KeyError.
        """
        self.num_qubits = num_qubits
        self.single_qubit_noise = single_qubit_noise
        self.instruction_list = instruction_list
        self.two_qubit_noise = {
            gate : {pair : payload for pair, payload in pairs.items()}
            for gate, pairs in two_qubit_noise.items()
        }
        os.environ["QULACS_NUM_THREADS"] = str(num_cores)

    def solve(self,
              qubits:list[int])->np.ndarray[np.float64]:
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
        state = DensityMatrix(self.num_qubits)
        exp = lambda x: np.exp(1j * x)
        instruction_map = {
            "x": lambda q, p: gate.X(q[0]),
            "sx": lambda q, p: gate.sqrtX(q[0]),
            "rz": lambda q, p: gate.RotZ(q[0], p),
            "rx": lambda q, p: gate.RotX(q[0], p),
            "cz": lambda q, p: gate.CZ(q[0], q[1]),
            "ecr": lambda q, p: gate.DenseMatrix(q, (1 / np.sqrt(2)) * np.array([[0, 1, 0, 1j], [1, 0, -1j, 0], [0, 1j, 0, 1], [-1j, 0, 1, 0]])),
            "rzz": lambda q, p: gate.DenseMatrix(q, np.array([[exp(-p/2), 0, 0, 0], [0, exp(p/2), 0, 0], [0, 0, exp(p/2), 0], [0, 0, 0, exp(-p/2)]])),
            "unitary": lambda q, p: gate.DenseMatrix(q, p) if len(q) > 1 else gate.DenseMatrix(q[0], p)
        }
        noise_handlers = {
            "x" : lambda q: gate.CPTP([gate.DenseMatrix(q[0],
                                                        self.single_qubit_noise[q[0]]["x"][k]) for k in range(len(self.single_qubit_noise[q[0]]["x"]))]),
            "sx" : lambda q: gate.CPTP([gate.DenseMatrix(q[0],
                                                        self.single_qubit_noise[q[0]]["sx"][k]) for k in range(len(self.single_qubit_noise[q[0]]["sx"]))]),
            "rx" : lambda q: gate.CPTP([gate.DenseMatrix(q[0],
                                                        self.single_qubit_noise[q[0]]["rx"][k]) for k in range(len(self.single_qubit_noise[q[0]]["rx"]))]),
            "rz" : lambda q: gate.CPTP([gate.DenseMatrix(q[0],
                                                        self.single_qubit_noise[q[0]]["rz"][k]) for k in range(len(self.single_qubit_noise[q[0]]["rz"]))]),
            "ecr": lambda q: gate.CPTP([gate.DenseMatrix([q[0], q[1]], 
                                                        self.two_qubit_noise["ecr"][tuple(q)][k]) for k in range(len(self.two_qubit_noise["ecr"][tuple(q)]))]),
            "cz": lambda q: gate.CPTP([gate.DenseMatrix([q[0], q[1]], 
                                                        self.two_qubit_noise["cz"][tuple(q)][k]) for k in range(len(self.two_qubit_noise["cz"][tuple(q)]))]),
            "rzz": lambda q: gate.CPTP([gate.DenseMatrix([q[0], q[1]],
                                                         self.two_qubit_noise["rzz"][tuple(q)][k]) for k in range(len(self.two_qubit_noise["rzz"][tuple(q)]))]),
            "unitary": lambda q: gate.DenseMatrix(list(q), np.eye(2 ** len(q)))
        }

        for entry in self.instruction_list:
            gate_name = entry[0]
            qubit_index = entry[1]
            parameter = entry[2]
            instruction_map[gate_name](qubit_index, parameter)
            circuit.add_gate(instruction_map[gate_name](qubit_index, parameter))
            circuit.add_gate(noise_handlers[gate_name](qubit_index))
        circuit.update_quantum_state(state)
        if len(qubits) == self.num_qubits:
            probs = np.diag(state.get_matrix()).real
        else:
            trace_qubits = [i for i in range(self.num_qubits) if i not in qubits]
            probs = np.diag(partial_trace(state, trace_qubits).get_matrix()).real
        del state, circuit, instruction_map, noise_handlers, exp
        return np.asarray(probs.real, order="C")