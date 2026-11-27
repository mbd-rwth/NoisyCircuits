# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module provides the exact decomposition for several single and two qubit gates using only the basis gates of the IBM Heron QPU (``rz``, ``sx``, ``x``, ``cz`` and, with fractional gates, ``rx`` and ``rzz``). Two-qubit gates between qubits that are not coupled are routed with SWAPs, and native ``cz`` instructions are emitted in the direction given by the coupling map. The class implements the abstract class `Decomposition`, which validates the arguments. It is selected through the ``"heron"`` entry of the basis gate set (``NoisyCircuits.utils.GateSet``) when a QuantumCircuit is created with ``backend_qpu_type="heron"``.
"""

import numpy as np
from NoisyCircuits.utils.SwapSequence import QubitCouplingMap
from NoisyCircuits.utils.Decomposition import Decomposition

class HeronDecomposition(Decomposition):
    """
    Class for Quantum Gate Application for the IBM Heron QPU Architectures.

    Parameters
    ----------
    num_qubits : int
        The number of qubits in the quantum circuit.
    connectivity : dict
        Undirected adjacency of the qubits, ``{q: [neighbours]}``, in logical qubit indices.
    qubit_map : list[tuple]
        The native directed couplings ``(q0, q1)`` in logical qubit indices. Every coupled pair of connectivity must appear here in one direction; it sets the qubit order of the emitted ``cz`` instructions.
    use_fractional : bool
        Whether ``rx`` and ``rzz`` are emitted as native fractional gates. If False, they are decomposed into ``rz``, ``sx``, ``x`` and ``cz``. Defaults to False (QuantumCircuit passes its own use_fractional, which defaults to True).

    Attributes
    ----------
    instruction_list : list
        The emitted basis-gate instructions (format in the Notes).
    qubit_coupling : QubitCouplingMap
        Computes the SWAP routes between qubits that are not coupled.

    Notes
    -----
    - Basis gates: ``rz``, ``sx``, ``x``, ``cz``; with use_fractional also ``rx`` and ``rzz``. Every other gate is decomposed into these. With use_fractional, all gates built on RX or RZZ (e.g. Y, Z, CX, RXX, RYY, CRX, CRY, CRZ) use the native ``rx``/``rzz`` as well.
    - Routing: a two-qubit gate on qubits that are not coupled in connectivity moves the second qubit along a shortest path next to the first one with SWAP primitives (`apply_swap_decomposition`), applies the gate and moves it back with the same SWAPs in reverse order. The logical-to-physical mapping is therefore unchanged after every gate.
    - instruction_list entries: ``[name, [q, q], param]`` for single-qubit gates (``param`` is 0 for ``x`` and ``sx``), ``[name, [q0, q1], param]`` for ``cz`` (param 0) and ``rzz``, and ``["unitary", qubits, matrix]`` for `apply_unitary`.
    - The constructor parameters are documented here; overrides without their own docstring behave as described in `Decomposition`. All gate methods return None.
    """
    def __init__(self,
                 num_qubits:int,
                 connectivity:dict,
                 qubit_map:list[tuple],
                 use_fractional:bool = False
                 ):
        """
        Initializes the HeronDecomposition class.
        """
        super().__init__(num_qubits=num_qubits)
        self.instruction_list = []
        self.num_qubits = num_qubits
        self.connectivity = connectivity
        self.qubit_map = qubit_map
        self.qubit_coupling = QubitCouplingMap(num_qubits=self.num_qubits, connectivity=self.connectivity)
        self.use_fractional = use_fractional

    def X(self,
          qubit:int):
        if super().X(qubit=qubit):
            self.instruction_list.append(["x", [qubit, qubit], 0])

    def SX(self,
           qubit:int):
        if super().SX(qubit=qubit):
            self.instruction_list.append(["sx", [qubit, qubit], 0])
    
    def RZ(self,
           theta:int|float,
           qubit:int):
        if super().RZ(theta=theta, qubit=qubit):
            self.instruction_list.append(["rz", [qubit, qubit], theta])
    
    def RX(self,
           theta:int|float,
           qubit:int):
        """
        Applies the RX gate (matrix in `Decomposition.RX`). With use_fractional, emits one native ``rx`` instruction; otherwise the sequence rz(π/2), sx, rz(2π + θ), sx, rz(5π/2), x.

        Parameters
        ----------
        theta : int | float
            The rotation angle.
        qubit : int
            The target qubit.

        Returns
        -------
        None

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If qubit is not an integer.
        ValueError
            If the qubit is out of range.
        """
        if super().RX(theta=theta, qubit=qubit):
            if self.use_fractional:
                self.instruction_list.append(["rx", [qubit, qubit], theta])
            else:
                self.RZ(theta=np.pi/2, qubit=qubit)
                self.SX(qubit=qubit)
                self.RZ(theta=2*np.pi + theta, qubit=qubit)
                self.SX(qubit=qubit)
                self.RZ(theta=5*np.pi/2, qubit=qubit)
                self.X(qubit=qubit)
    
    def RY(self,
           theta:int|float,
           qubit:int):
        if super().RY(theta=theta, qubit=qubit):
            self.X(qubit=qubit)
            self.SX(qubit=qubit)
            self.RZ(theta=-theta, qubit=qubit)
            self.SX(qubit=qubit)

    def H(self,
          qubit:int):
        if super().H(qubit=qubit):
            self.SX(qubit=qubit)
            self.RZ(theta=np.pi/2, qubit=qubit)
            self.SX(qubit=qubit)
    
    def Z(self,
          qubit:int):
        if super().Z(qubit=qubit):
            self.X(qubit=qubit)
            self.RX(theta=np.pi, qubit=qubit)
            self.RZ(theta=-np.pi, qubit=qubit)

    def Y(self,
          qubit:int):
        if super().Y(qubit=qubit):
            self.RY(theta=-np.pi, qubit=qubit)
            self.RX(theta=np.pi, qubit=qubit)
            self.X(qubit=qubit)
    
    def apply_swap_decomposition(self,
                                 qubit1:int,
                                 qubit2:int):
        """
        Applies the SWAP primitive between two coupled qubits without routing: three rounds of ``sx`` on both qubits followed by ``cz``, then RX(π) and X on qubit1 (RX native or decomposed, depending on use_fractional).

        Parameters
        ----------
        qubit1 : int
            The first qubit.
        qubit2 : int
            The second qubit, coupled to qubit1 in the connectivity.

        Returns
        -------
        None

        Raises
        ------
        TypeError
            If qubit1/qubit2 is not an integer.
        ValueError
            If qubit1/qubit2 is out of range.
        """
        if super().apply_swap_decomposition(qubit1=qubit1, qubit2=qubit2):
            self.SX(qubit=qubit1)
            self.SX(qubit=qubit2)
            self.CZ(control=qubit1, target=qubit2)
            self.SX(qubit=qubit1)
            self.SX(qubit=qubit2)
            self.CZ(control=qubit1, target=qubit2)
            self.SX(qubit=qubit1)
            self.SX(qubit=qubit2)
            self.CZ(control=qubit1, target=qubit2)
            self.RX(theta=np.pi, qubit=qubit1)
            self.X(qubit=qubit1)

    def CZ(self,
           control:int,
           target:int):
        """
        Applies the CZ gate (matrix in `Decomposition.CZ`). Routes the target next to the control if the qubits are not coupled, then emits one native ``cz`` instruction whose qubit order is the direction listed in qubit_map (CZ is symmetric, so the order does not change the result).

        Parameters
        ----------
        control : int
            The control qubit.
        target : int
            The target qubit.

        Returns
        -------
        None

        Raises
        ------
        TypeError
            If control/target is not an integer.
        ValueError
            If the control/target is out of range.
        """
        if super().CZ(control=control, target=target):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            match_qubits = next((t for t in self.qubit_map if phys_control in t and phys_target in t), None)
            if phys_control == match_qubits[0] and phys_target == match_qubits[1]:
                self.instruction_list.append(["cz", [phys_control, phys_target], 0])
            else:
                self.instruction_list.append(["cz", [phys_target, phys_control], 0])
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
    
    def RZZ(self,
            theta:int|float,
            qubit1:int,
            qubit2:int):
        """
        Applies the RZZ gate (matrix in `Decomposition.RZZ`). Routes qubit2 next to qubit1 if the qubits are not coupled. With use_fractional, emits one native ``rzz`` instruction; otherwise a sequence of two ``cz`` with ``rz`` and ``sx`` on qubit2.

        Parameters
        ----------
        theta : int | float
            The angle of rotation.
        qubit1 : int
            The first qubit.
        qubit2 : int
            The second qubit.

        Returns
        -------
        None

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If qubit1/qubit2 is not an integer.
        ValueError
            If qubit1/qubit2 is out of range.
        """
        if super().RZZ(theta=theta, qubit1=qubit1, qubit2=qubit2):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=qubit1, logical_target=qubit2)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            if self.use_fractional:
                self.instruction_list.append(["rzz", [phys_control, phys_target], theta])
            else:
               self.RZ(np.pi/2, phys_target)
               self.SX(phys_target)
               self.RZ(np.pi, phys_target)
               self.CZ(phys_control, phys_target)
               self.SX(phys_target)
               self.RZ(theta-np.pi, phys_target)
               self.SX(phys_target)
               self.RZ(np.pi, phys_target)
               self.CZ(phys_control, phys_target)
               self.SX(phys_target)
               self.RZ(np.pi/2, phys_target)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])

    def RXX(self,
            theta:int|float,
            qubit1:int,
            qubit2:int):
        if super().RXX(theta=theta, qubit1=qubit1, qubit2=qubit2):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=qubit1, logical_target=qubit2)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RX(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=-np.pi/2, qubit=phys_target)
            self.RX(theta=-np.pi/2, qubit=phys_target)
            self.RZ(theta=-np.pi/2, qubit=phys_target)
            self.RZZ(theta=theta, qubit1=phys_control, qubit2=phys_target)
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RX(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=-np.pi/2, qubit=phys_target)
            self.RX(theta=-np.pi/2, qubit=phys_target)
            self.RZ(theta=-np.pi/2, qubit=phys_target)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])

    def RYY(self, 
            theta:int|float, 
            qubit1:int, 
            qubit2:int):
        if super().RYY(theta=theta, qubit1=qubit1, qubit2=qubit2):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=qubit1, logical_target=qubit2)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RX(theta=np.pi/2, qubit=phys_control)
            self.RX(theta=np.pi/2, qubit=phys_target)
            self.RZZ(theta=theta, qubit1=phys_control, qubit2=phys_target)
            self.RX(theta=-np.pi/2, qubit=phys_control)
            self.RX(theta=-np.pi/2, qubit=phys_target)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
    
    def CX(self,
           control:int,
           target:int):
        if super().CX(control=control, target=target):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.CZ(control=phys_control, target=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.RX(theta=-np.pi, qubit=phys_control)
            self.X(qubit=phys_control)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
    
    def ECR(self,
            control:int,
            target:int):
        if super().ECR(control=control, target=target):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RZ(theta=np.pi/2, qubit=phys_control)
            self.SX(qubit=phys_target)
            self.RZ(theta=-np.pi/2, qubit=phys_target)
            self.RX(theta=-np.pi/2, qubit=phys_target)
            self.RZ(theta=-np.pi/2, qubit=phys_target)
            self.CZ(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=-np.pi/2, qubit=phys_target)
            self.RX(theta=-np.pi/2, qubit=phys_target)
            self.RZ(theta=-np.pi/2, qubit=phys_target)
            self.RZ(theta=2*np.pi, qubit=phys_control)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])

    def CY(self,
           control:int,
           target:int):
        if super().CY(control=control, target=target):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RX(theta=np.pi/2, qubit=phys_target)
            self.CZ(control=phys_control, target=phys_target)
            self.RX(theta=-np.pi/2, qubit=phys_target)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
    
    def CRX(self,
            theta:int|float,
            control:int,
            target:int):
        if super().CRX(theta=theta, control=control, target=target):    
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=(np.pi + theta)/2, qubit=phys_target)
            self.RZZ(theta=-theta/2, qubit1=phys_control, qubit2=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.RX(theta=-np.pi, qubit=phys_control)
            self.X(qubit=phys_control)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
    
    def CRY(self,
            theta:int|float,
            control:int,
            target:int):
        if super().CRY(theta=theta, control=control, target=target):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=3*np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=(5*np.pi + theta)/2, qubit=phys_target)
            self.RZZ(theta=-theta/2, qubit1=phys_control, qubit2=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=5*np.pi/2, qubit=phys_target)
            self.RX(theta=2*np.pi, qubit=phys_control)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])

    def CRZ(self,
            theta:int|float,
            control:int,
            target:int):
        if super().CRZ(theta=theta, control=control, target=target):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RZ(theta=theta/2, qubit=phys_target)
            self.RZZ(theta=-theta/2, qubit1=phys_control, qubit2=phys_target)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
    
    def SWAP(self,
             qubit1:int,
             qubit2:int):
        """
        Exchanges the states of two qubits (matrix in `Decomposition.SWAP`). If the qubits are coupled, applies one SWAP primitive (`apply_swap_decomposition`); otherwise applies SWAP primitives along a shortest path from qubit1 to qubit2 and back (2d - 1 primitives for a path of length d), which leaves all other qubits in place.

        Parameters
        ----------
        qubit1 : int
            The first qubit.
        qubit2 : int
            The second qubit.

        Returns
        -------
        None

        Raises
        ------
        TypeError
            If qubit1/qubit2 is not an integer.
        ValueError
            - If qubit1/qubit2 is out of range.
            - If there is no path between the qubits in the connectivity.
        """
        if super().SWAP(qubit1=qubit1, qubit2=qubit2):
            physical1 = self.qubit_coupling.logical_to_physical[qubit1]
            physical2 = self.qubit_coupling.logical_to_physical[qubit2]
            if physical2 in self.qubit_coupling.connectivity.get(physical1, []) or physical1 in self.qubit_coupling.connectivity.get(physical2, []):
                self.apply_swap_decomposition(qubit1=physical1, qubit2=physical2)
            else:
                path = self.qubit_coupling.find_shortest_path(physical1, physical2)
                current_pos = physical1
                for i in range(1, len(path)):
                    next_pos = path[i]
                    self.apply_swap_decomposition(qubit1=current_pos, qubit2=next_pos)
                    current_pos = next_pos
                for i in range(len(path) - 2, 0, -1):
                    prev_pos = path[i-1]
                    curr_pos = path[i]
                    self.apply_swap_decomposition(qubit1=curr_pos, qubit2=prev_pos)
    
    def apply_unitary(self, 
                      unitary_matrix:np.ndarray,
                      qubits:list[int]):
        """
        Validates the matrix (see `Decomposition.apply_unitary`) and appends it as one ``["unitary", qubits, unitary_matrix]`` instruction. The matrix is not decomposed into basis gates and not routed, so the qubits need not be coupled. The first listed qubit is the most significant bit of the matrix index.

        Parameters
        ----------
        unitary_matrix : np.ndarray
            The unitary matrix to apply, of shape (2**len(qubits), 2**len(qubits)).
        qubits : list[int]
            The qubits the matrix acts on.

        Returns
        -------
        None

        Raises
        ------
        TypeError, ValueError, IndexError, NonSquareMatrixError, ShapeMismatchError, NonUnitaryMatrixError
            As in `Decomposition.apply_unitary`.
        """
        if super().apply_unitary(unitary_matrix, qubits):
            self.instruction_list.append(["unitary", qubits, unitary_matrix])