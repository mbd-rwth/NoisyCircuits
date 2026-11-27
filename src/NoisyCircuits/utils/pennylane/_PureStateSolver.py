# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module provides the ability for the QuantumCircuit module to perform a pure statevector simulation for a specific quantum circuit using pennylane (the lightning.qubit device) as a quantum circuit simulation backend. Alternatively, the user can opt to use just this method to perform a pure statevector simulation using a custom instruction set as long as the gates applied belong to the set of gates pre-defined by the QPU basis gates from the IBM Eagle/Heron QPU architectures. It is recommended to run all simulations via the QuantumCircuit module in order to allow for the correct decomposition of quantum gates according to the QPU's basis gates.

Each instruction is a list ``[gate_name, qubits, parameter]``. Single-qubit gates repeat the qubit (``["rx", [0, 0], np.pi]``), two-qubit gates list control and target (``["cz", [0, 1], 0]``), and the parameter is the rotation angle in radians or 0 for gates without a parameter. For ``"unitary"`` entries the parameter is the matrix and the first listed qubit is the most significant bit of the matrix.

Unlike the custom, qiskit and qulacs backends, the output is in big-endian order: qubit 0 is the most significant bit of the state index.

Example:
    >>> import numpy as np
    >>> from NoisyCircuits.utils.pennylane import PureStateSolver
    >>> instruction_list = [["rx", [0, 0], np.pi], ["cz", [0, 1], 0]]
    >>> solver = PureStateSolver(num_qubits=2, instruction_list=instruction_list, num_cores=1, return_statevector=False)
    >>> np.round(solver.solve(), 6)
    array([0., 0., 1., 0.])
    >>> solver.return_statevector = True
    >>> np.round(solver.solve(), 6)
    array([ 0.+0.j,  0.+0.j,  0.-1.j, -0.-0.j])

This module contains only one class `PureStateSolver` which has only one callable function `solve()`, which takes no arguments.
"""
import pennylane as qml
from pennylane import numpy as np


class PureStateSolver:
    """
    Class to solve quantum circuits using pure statevector simulations without noise.
    """
    def __init__(self,
                 num_qubits:int,
                 instruction_list:list,
                 num_cores:int,
                 return_statevector:bool
                )->None:
        """
        Initializes the PureStateSolver.

        Parameters
        ----------
        num_qubits : int
            The number of qubits in the circuit.
        instruction_list : list
            The list of instructions to be applied.
        num_cores : int
            The number of CPU cores to use for the simulation. Unused (see Notes); there is no default value.
        return_statevector : bool
            Whether to return the statevector instead of probabilities.

        Notes
        -----
        The input argument `num_cores` is unused with pennylane as a solver backend as pennylane does not support parallel statevector simulation.
        """
        self.num_qubits = num_qubits
        self.instruction_list = instruction_list
        self.return_statevector = return_statevector
        
    def solve(self)->np.ndarray[np.float64]|np.ndarray[np.complex128]:
        """
        Performs the quantum circuit simulation using pure statevector methods.

        Returns
        -------
        np.ndarray[np.float64] | np.ndarray[np.complex128]
            The probabilities of all 2^n basis states, or the statevector if `return_statevector` is True. Both are in big-endian order (qubit 0 is the most significant bit of the state index).
        """
        dev = qml.device("lightning.qubit", wires=self.num_qubits)

        @qml.qnode(dev)
        def run_circuit(qubits:list[int], 
                        return_statevector:bool=self.return_statevector
                        )->np.ndarray[np.float64] | np.ndarray[np.complex128]:
            """
            Function to run the quantum circuit defined by the instruction list.

            Parameters
            ----------
            qubits : list[int]
                The list of qubits for which to compute the probabilities (`solve` passes all qubits).
            return_statevector : bool
                Whether to return the statevector or the probabilities (defaults to the value of `self.return_statevector` when `solve` is called).

            Returns
            -------
            np.ndarray[np.float64] | np.ndarray[np.complex128]
                The big-endian joint probabilities of `qubits` (in the listed order) if return_statevector is False, otherwise the big-endian statevector of the quantum circuit.
            """
            instruction_map = {
                "x": lambda q: qml.X(q[0]),
                "sx": lambda q: qml.SX(q[0]),
                "rz": lambda t, q: qml.RZ(t, q[0]),
                "rx": lambda t,q: qml.RX(t, q[0]),
                "ecr": lambda q: qml.ECR(q),
                "cz": lambda q: qml.CZ(q),
                "rzz": lambda t,q: qml.IsingZZ(t, q),
                "unitary": lambda p, q: qml.QubitUnitary(p, q),
            }
            for entry in self.instruction_list:
                gate_instruction = entry[0]
                qubit_added = entry[1]
                params = entry[2]
                if gate_instruction in ["rz", "rx", "unitary", "rzz"]:
                    instruction_map[gate_instruction](params, qubit_added)
                else:
                    instruction_map[gate_instruction](qubit_added)
            if return_statevector:
                return qml.state()
            else:
                return qml.probs(wires=qubits)
        
        output = run_circuit(list(range(self.num_qubits)))
        return output