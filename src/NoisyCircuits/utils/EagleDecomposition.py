# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module provides the exact decomposition for several single and two qubit gates using only the basis gates of the IBM Eagle QPU (``rz``, ``sx``, ``x``, ``ecr``). Eagle is deprecated and no hardware is available; simulations can still be performed with previously stored noise information. Two-qubit gates between qubits that are not coupled are routed with SWAPs, and ``ecr`` is emitted only in the native directions given by the coupling map. The class implements the abstract class `Decomposition`, which validates the arguments. It is selected through the ``"eagle"`` entry of the basis gate set (``NoisyCircuits.utils.GateSet``) when a QuantumCircuit is created with ``backend_qpu_type="eagle"``.
"""

import numpy as np
from NoisyCircuits.utils.SwapSequence import QubitCouplingMap
from NoisyCircuits.utils.Decomposition import Decomposition

class EagleDecomposition(Decomposition):
    """
    Class for Quantum Gate Application for the IBM Eagle QPU Architectures.

    Parameters
    ----------
    num_qubits : int
        The number of qubits in the quantum circuit.
    connectivity : dict
        Undirected adjacency of the qubits, ``{q: [neighbours]}``, in logical qubit indices.
    qubit_map : list[tuple]
        The native directed couplings ``(q0, q1)`` (``ecr`` with q0 as control) in logical qubit indices. Every coupled pair of connectivity must appear here in one direction.
    use_fractional : bool
        Accepted for interface compatibility and ignored, as Eagle has no fractional gates. Defaults to False.

    Attributes
    ----------
    instruction_list : list
        The emitted basis-gate instructions (format in the Notes).
    qubit_coupling : QubitCouplingMap
        Computes the SWAP routes between qubits that are not coupled.

    Notes
    -----
    - Basis gates: ``rz``, ``sx``, ``x``, ``ecr``. Every other gate is decomposed into these.
    - Routing: a two-qubit gate on qubits that are not coupled in connectivity moves the second qubit along a shortest path next to the first one with SWAP primitives (`apply_swap_decomposition`), applies the gate and moves it back with the same SWAPs in reverse order. The logical-to-physical mapping is therefore unchanged after every gate.
    - instruction_list entries: ``[name, [q, q], param]`` for single-qubit gates (``param`` is 0 for ``x`` and ``sx``), ``["ecr", [q0, q1], 0]`` with (q0, q1) a direction listed in qubit_map, and ``["unitary", qubits, matrix]`` for `apply_unitary`.
    - The constructor parameters are documented here; overrides without their own docstring behave as described in `Decomposition`. All gate methods return None.
    """
    def __init__(self,
                 num_qubits:int,
                 connectivity:dict,
                 qubit_map:list[tuple],
                 use_fractional:bool=False
                ):
        """
        Initializes the EagleDecomposition class.
        """
        super().__init__(num_qubits=num_qubits)
        self.instruction_list = []
        self.num_qubits = num_qubits
        self.connectivity = connectivity
        self.qubit_map = qubit_map
        self.qubit_coupling = QubitCouplingMap(num_qubits=self.num_qubits, connectivity=self.connectivity)

    def RZ(self, 
           theta:int|float,
           qubit:int)->None:
        if super().RZ(theta=theta, qubit=qubit):
            self.instruction_list.append(["rz", [qubit, qubit], theta])

    def SX(self,
           qubit:int)->None:
        if super().SX(qubit=qubit):
            self.instruction_list.append(["sx", [qubit, qubit], 0])

    def X(self,
          qubit:int)->None:
        if super().X(qubit=qubit):
            self.instruction_list.append(["x", [qubit, qubit], 0])

    def RY(self,
           theta:int|float,
           qubit:int)->None:
        if super().RY(theta=theta, qubit=qubit):
            self.X(qubit=qubit)
            self.SX(qubit=qubit)
            self.RZ(theta=-theta, qubit=qubit)
            self.SX(qubit=qubit)

    def RX(self,
           theta:int|float,
           qubit:int):
        if super().RX(theta=theta, qubit=qubit):
            self.RZ(theta=np.pi/2, qubit=qubit)
            self.SX(qubit=qubit)
            self.RZ(theta=2*np.pi + theta, qubit=qubit)
            self.SX(qubit=qubit)
            self.RZ(theta=5*np.pi/2, qubit=qubit)
            self.X(qubit=qubit)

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

    def ECR(self,
            control:int,
            target:int):
        """
        Applies the ECR gate (matrix in `Decomposition.ECR`). Routes the target next to the control if the qubits are not coupled. If (control, target) is a native direction in qubit_map, emits one ``ecr`` instruction; otherwise emits ``ecr`` in the native direction (target, control), surrounded by ``rz`` and ``sx`` gates on both qubits.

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
            If control/target is out of range.
        """
        if super().ECR(control=control, target=target):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            match_qubits = next((t for t in self.qubit_map if phys_control in t and phys_target in t), None)
            if phys_control == match_qubits[0] and phys_target == match_qubits[1]:
                self.instruction_list.append(["ecr", [phys_control, phys_target], 0])
            else:
                self.RZ(theta=np.pi/2, qubit=phys_control)
                self.RZ(theta=-np.pi/2, qubit=phys_target)
                self.SX(qubit=phys_control)
                self.SX(qubit=phys_target)
                self.RZ(theta=-np.pi/2, qubit=phys_control)
                self.RZ(theta=np.pi/2, qubit=phys_target)
                self.instruction_list.append(["ecr", [phys_target, phys_control], 0])
                self.RZ(theta=np.pi/2, qubit=phys_control)
                self.RZ(theta=np.pi/2, qubit=phys_target)
                self.SX(qubit=phys_control)
                self.SX(qubit=phys_target)
                self.RZ(theta=np.pi/2, qubit=phys_control)
                self.RZ(theta=np.pi/2, qubit=phys_target)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])

    def apply_swap_decomposition(self, qubit1, qubit2):
        """
        Applies the SWAP primitive between two coupled qubits without routing: three ECR gates with control qubit1, qubit2 and qubit1 (via `ECR`, so a non-native direction gets the ``rz``/``sx`` wrapper), interleaved with ``rz`` and ``sx``.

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
            self.RZ(theta=-np.pi/2, qubit=qubit1)
            self.SX(qubit=qubit2)
            self.ECR(control=qubit1, target=qubit2)
            self.SX(qubit=qubit1)
            self.RZ(theta=-np.pi/2, qubit=qubit2)
            self.ECR(control=qubit2, target=qubit1)
            self.RZ(theta=-np.pi/2, qubit=qubit1)
            self.SX(qubit=qubit2)
            self.ECR(control=qubit1, target=qubit2)

    def CZ(self,
           control:int,
           target:int):
        if super().CZ(control=control, target=target):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.RX(theta=-np.pi/2, qubit=phys_control)
            self.SX(qubit=phys_control)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])

    def CY(self,
           control:int,
           target:int):
        if super().CY(control=control, target=target):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=-np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.RZ(theta=np.pi, qubit=phys_control)
            self.SX(qubit=phys_control)
            self.RZ(theta=np.pi, qubit=phys_control)
            self.SX(qubit=phys_control)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])

    def CX(self,
           control:int,
           target:int):
        if super().CX(control=control, target=target):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=control, logical_target=target)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=-np.pi, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=-np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=-np.pi, qubit=phys_control)
            self.SX(qubit=phys_control)
            self.RZ(theta=np.pi, qubit=phys_control)
            self.SX(qubit=phys_control)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])

    def RZZ(self,
            theta:int|float,
            qubit1:int,
            qubit2:int):
        if super().RZZ(theta=theta, qubit1=qubit1, qubit2=qubit2):
            forward_swaps, reverse_swaps, phys_control, phys_target = self.qubit_coupling.generate_swap_sequence(logical_control=qubit1, logical_target=qubit2)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=-np.pi, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=-np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=(theta - np.pi), qubit=phys_target)
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.SX(qubit=phys_target)
            self.RZ(theta=-np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RY(theta=2*np.pi, qubit=phys_control)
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
            self.RZ(theta=np.pi, qubit=phys_control)
            self.RZ(theta=np.pi, qubit=phys_target)
            self.SX(qubit=phys_control)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_control)
            self.RZ(theta=2*np.pi, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=np.pi+theta, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.SX(qubit=phys_control)
            self.SX(qubit=phys_target)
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
            self.RZ(theta=np.pi/2, qubit=phys_control)
            self.SX(qubit=phys_control)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=3*np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=np.pi+theta, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=np.pi/2, qubit=phys_control)
            self.SX(qubit=phys_control)
            self.RZ(theta=np.pi/2, qubit=phys_control)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
    
    def SWAP(self,
             qubit1:int,
             qubit2:int):
        """
        Exchanges the states of two qubits (matrix in `Decomposition.SWAP`). If the qubits are coupled, applies one SWAP primitive (`apply_swap_decomposition`); otherwise moves qubit2 next to qubit1 along a shortest path, applies one SWAP primitive and moves it back (2d - 1 primitives for a path of length d), which leaves all other qubits in place.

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
            forward_swaps, reverse_swaps, qubits_1, qubits_2 = self.qubit_coupling.generate_swap_sequence(logical_control=qubit1, logical_target=qubit2)
            for swap in forward_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
            self.apply_swap_decomposition(qubit1=qubits_1, qubit2=qubits_2)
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
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=-np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=(np.pi - theta)/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=np.pi-theta/2, qubit=phys_target)
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.SX(qubit=phys_target)
            self.RZ(theta=-np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi/2, qubit=phys_target)
            self.SX(qubit=phys_control)
            self.RZ(theta=np.pi, qubit=phys_control)
            self.SX(qubit=phys_control)
            self.RZ(theta=np.pi, qubit=phys_control)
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
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi+0.5*theta, qubit=phys_target)
            self.X(qubit=phys_target)
            self.RZ(theta=np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi-0.5*theta, qubit=phys_target)
            self.X(qubit=phys_target)
            self.RZ(theta=np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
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
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=np.pi+0.5*theta, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=-np.pi/2, qubit=phys_control)
            self.RZ(theta=np.pi-0.5*theta, qubit=phys_target)
            self.SX(qubit=phys_target)
            self.RZ(theta=np.pi, qubit=phys_target)
            self.ECR(control=phys_control, target=phys_target)
            self.X(qubit=phys_control)
            self.RZ(theta=2*np.pi, qubit=phys_control)
            for swap in reverse_swaps:
                self.apply_swap_decomposition(qubit1=swap[0], qubit2=swap[1])
    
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
        if super().apply_unitary(unitary_matrix=unitary_matrix, qubits=qubits):
            self.instruction_list.append(["unitary", qubits, unitary_matrix])