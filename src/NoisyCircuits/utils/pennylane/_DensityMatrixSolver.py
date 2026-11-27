# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module provides the ability for the QuantumCircuit module to perform a density matrix simulation for a specific quantum circuit using pennylane (the default.mixed device) as a quantum circuit simulation backend. Alternatively, the user can opt to use just this method to perform a density matrix simulation using a custom instruction set with a custom noise model for single qubit and two qubit gates, as long as the gates applied belong to the set of gates pre-defined by the QPU basis gates from the IBM Eagle/Heron QPU architectures. The measurement error is not considered in this module and is only applied from within the QuantumCircuit module. For the full application of noise information from the quantum hardware, it is recommended to run all simulations via the QuantumCircuit module.

Each instruction is a list ``[gate_name, qubits, parameter]``. Single-qubit gates repeat the qubit (``["rx", [0, 0], np.pi]``), two-qubit gates list control and target (``["cz", [0, 1], 0]``), and the parameter is the rotation angle in radians or 0 for gates without a parameter.

Example:
    >>> import numpy as np
    >>> from NoisyCircuits.utils.pennylane import DensityMatrixSolver
    >>> p = 0.1
    >>> bit_flip = [np.sqrt(1 - p) * np.eye(2), np.sqrt(p) * np.array([[0, 1], [1, 0]])]
    >>> single_qubit_noise = {0: {"rx": bit_flip}, 1: {"rx": bit_flip}}
    >>> two_qubit_noise = {"cz": {(0, 1): [np.eye(4)]}}
    >>> instruction_list = [["rx", [0, 0], np.pi], ["cz", [0, 1], 0]]
    >>> solver = DensityMatrixSolver(num_qubits=2, single_qubit_noise=single_qubit_noise, two_qubit_noise=two_qubit_noise, instruction_list=instruction_list)
    >>> np.round(solver.solve(qubits=[0, 1]), 6)
    array([0.1, 0. , 0.9, 0. ])
    >>> np.round(solver.solve(qubits=[0]), 6)
    array([0.1, 0.9])

Unlike the custom, qiskit and qulacs backends, the output of `solve(qubits=[0, 1])` is in big-endian order (index 2 means qubit 0 in state 1 and qubit 1 in state 0).

This module contains only one class `DensityMatrixSolver` which has only one callable function `solve(qubits)` whose argument is the list of qubits to be measured.
"""

import pennylane as qml
from pennylane import numpy as np
import numpy as npy


class DensityMatrixSolver:
    """
    Class to solve quantum circuits using density matrices. Assumes that the circuit is defined with the qubit map already implemented.
    """
    def __init__(self,
                 num_qubits:int,
                 single_qubit_noise:dict,
                 two_qubit_noise:dict,
                 instruction_list:list,
                 num_cores:int=None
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
            Noise instructions for two qubit gates, ``{gate_name: {(q1, q2): [4x4 Kraus operators]}}``. Unlike the other backends, the Kraus operators are big-endian: ``q1`` is the most significant bit of the matrix index.
        instruction_list : list
            List of instructions to be executed on the circuit.
        num_cores : int, optional
            Number of CPU cores to use, but pennylane does not support single circuit parallelization so the parameter is unused and is only included for consistency with the QuantumCircuit class. Defaults to None.

        Raises
        ------
        TypeError
            - If num_qubits is not an integer.
            - If single_qubit_noise is not a dictionary.
            - If two_qubit_noise is not a dictionary.
            - If instruction_list is not a list.
        ValueError
            - If num_qubits is less than 1.

        Notes
        -----
        Every gate in the instruction list except "unitary" must have noise operators for its qubit (single qubit gates) or its ordered qubit pair (two qubit gates); otherwise `solve` raises a KeyError.
        """
        if not isinstance(num_qubits, int):
            raise TypeError("num_qubits must be an integer")
        if not isinstance(single_qubit_noise, dict):
            raise TypeError("single_qubit_noise must be a dictionary")
        if not isinstance(two_qubit_noise, dict):
            raise TypeError("two_qubit_noise must be a dictionary")
        if not isinstance(instruction_list, list):
            raise TypeError("instruction_list must be a list")
        if num_qubits < 1:
            raise ValueError("num_qubits must be greater than or equal to 1")
        self.num_qubits = num_qubits
        self.single_qubit_noise = single_qubit_noise
        self.two_qubit_noise = two_qubit_noise
        self.instruction_list = instruction_list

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
            Joint probability distribution of the measured qubits (2^len(qubits) entries) in big-endian order over `qubits` in the listed order: the first listed qubit is the most significant bit. QuantumCircuit passes the qubits sorted in ascending order.
        """
        dev_mixed = qml.device("default.mixed", wires=self.num_qubits)

        @qml.qnode(dev_mixed)
        def run_circuit():
            """
            Internal function to run the quantum circuit.

            Returns
            -------
            np.ndarray[np.float64]
                Big-endian probabilities of `qubits` (``qml.probs(wires=qubits)``).
            """
            # Define gate execution functions
            gate_executors = {
                "x": lambda params, qubits: qml.X(qubits[0]),
                "sx": lambda params, qubits: qml.SX(qubits[0]),
                "rz": lambda params, qubits: qml.RZ(params, qubits[0]),
                "rx": lambda params, qubits: qml.RX(params, qubits[0]),
                "ecr": lambda params, qubits: qml.ECR(qubits),
                "cz": lambda params, qubits: qml.CZ(qubits),
                "rzz": lambda params, qubits: qml.IsingZZ(params, qubits),
                "unitary": lambda params, qubits: qml.QubitUnitary(params, qubits),
            }
            
            # Define noise application functions
            def apply_two_qubit_noise(gate, qubits):
                """
                Applies the two qubit noise channel of `gate` on the ordered qubit pair `qubits` (big-endian Kraus operators).
                """
                qml.QubitChannel(self.two_qubit_noise[gate][tuple(qubits)], wires=qubits)
            
            def apply_single_qubit_noise(gate, qubits):
                """
                Applies the single qubit noise channel of `gate` on the qubit `qubits` (an int).
                """
                qml.QubitChannel(self.single_qubit_noise[qubits][gate], wires=qubits)
            
            def no_noise(qubits):
                """
                Applies no noise; used for "unitary" instructions.
                """
                pass  # No noise applied
            
            # Direct lookup mapping for noise handlers - no conditionals needed
            noise_handlers = {
                "x": lambda qubits: apply_single_qubit_noise("x", qubits[0]),
                "sx": lambda qubits: apply_single_qubit_noise("sx", qubits[0]),
                "rz": lambda qubits: apply_single_qubit_noise("rz", qubits[0]),
                "rx": lambda qubits: apply_single_qubit_noise("rx", qubits[0]),
                "ecr": lambda qubits:apply_two_qubit_noise("ecr", qubits),
                "cz": lambda qubits: apply_two_qubit_noise("cz", qubits),
                "rzz": lambda qubits: apply_two_qubit_noise("rzz", qubits),
                "unitary": no_noise,
            }
            
            for entry in self.instruction_list:
                gate_instruction = entry[0]
                qubit_added = entry[1]
                params = entry[2]
                
                # Execute gate and apply noise using direct lookup - no conditionals
                gate_executors[gate_instruction](params, qubit_added)
                noise_handlers[gate_instruction](qubit_added)
            
            return qml.probs(wires=qubits)
        
        probs = run_circuit()
        return npy.asarray(probs, order="C")