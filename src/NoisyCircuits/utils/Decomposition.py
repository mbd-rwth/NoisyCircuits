# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module provides the abstract base class for gate decompositions. A decomposition translates the gates of the circuit-building API (``RZ``, ``CX``, ``SWAP``, ``apply_unitary``, ...) into the basis gates of one QPU and records them in its ``instruction_list``. The base class only validates the arguments; the QPU-specific subclasses (``HeronDecomposition``, ``EagleDecomposition`` or a user-defined class) emit the instructions.

A subclass is selected through the ``"gate_decomposition"`` entry of the basis gate set (see ``NoisyCircuits.utils.GateSet``) and is instantiated when a QuantumCircuit is constructed. The contract a subclass has to follow is described in the Notes of `Decomposition`.

This module includes the following classes:

- `Decomposition` - Abstract base class for the QPU-specific decompositions.
- `ShapeMismatchError` - Exception raised when the size of a unitary matrix does not match the number of qubits it is applied to.
- `NonSquareMatrixError` - Exception raised when a unitary matrix is not square.
- `NonUnitaryMatrixError` - Exception raised when a matrix is not unitary.
"""

from abc import ABC, abstractmethod
import numpy as np


class ShapeMismatchError(Exception):
    """Exception raised by `Decomposition.apply_unitary` when the matrix is not of size (2**len(qubits), 2**len(qubits))."""
    pass

class NonSquareMatrixError(Exception):
    """Exception raised by `Decomposition.apply_unitary` when the matrix is not square."""
    pass

class NonUnitaryMatrixError(Exception):
    """Exception raised by `Decomposition.apply_unitary` when U†U is not close to the identity (``numpy.allclose`` with default tolerances)."""
    pass


class Decomposition(ABC):
    """
    Abstract base class for quantum circuit decomposition which defines the interface for various quantum gate operations for different QPUs with varying basis gates.

    Parameters
    ----------
    num_qubits : int
        The number of qubits in the quantum circuit.

    Notes
    -----
    Contract for subclasses (see ``HeronDecomposition`` and ``EagleDecomposition``):

    - The constructor is called by QuantumCircuit with the keyword arguments ``num_qubits``, ``connectivity`` (undirected adjacency ``{q: [neighbours]}``), ``qubit_map`` (list of the native directed couplings ``(q0, q1)``) and ``use_fractional`` (bool), all qubit indices being logical indices 0 to num_qubits - 1. A subclass has to accept all four, even if it ignores some.
    - A subclass defines the attribute ``instruction_list`` (initially empty) and implements every abstract method. Each override calls the base method as a validation hook, ``if super().RZ(theta=theta, qubit=qubit): ...``; the base method raises on invalid arguments and returns True otherwise. The overrides themselves return None.
    - Each override appends basis-gate instructions to ``instruction_list``. Entries have the form ``[name, [q, q], param]`` for single-qubit gates (the qubit is repeated; ``param`` is 0 for gates without parameter), ``[name, [q0, q1], param]`` for two-qubit gates and ``["unitary", qubits, matrix]`` for `apply_unitary`. ``name`` must be one of the basis gates of the QPU.

    Convention of the two-qubit gate matrices given in the method docstrings: the first qubit argument (``q_0``, e.g. ``control``) is the most significant bit of the matrix index.
    """
    def __init__(self,
                 num_qubits:int)->None:
        """
        Initializes the Decomposition class.
        """
        self.num_qubits = num_qubits

    @abstractmethod
    def RZ(self,
           theta:int|float,
           qubit:int):
        r"""
        Applies the RZ gate which is a rotation around the Z-axis by an angle of :math:`\theta`. Effectively applies the unitary:

        .. math::

            RZ(\theta) = \begin{pmatrix}
            e^{-i\theta/2} & 0 \\
            0 & e^{i\theta/2}
            \end{pmatrix}

        Parameters
        ----------
        theta : int | float
            The rotation angle.
        qubit : int
            The target qubit.
        
        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If qubit is not an integer.
        ValueError
            If qubit is out of range.
        """
        if not isinstance(theta, (int, float)):
            raise TypeError("The angle theta must be an integer or float.")
        if not isinstance(qubit, int):
            raise TypeError("The target qubit must be an integer.")
        if qubit < 0 or qubit >= self.num_qubits:
            raise ValueError(f"The target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def SX(self,
           qubit:int):
        r"""
        Applies the SX gate which is a square root of the X gate. Effectively applies the unitary:

        .. math::

            SX = \frac{1}{2}\begin{pmatrix}
            1+i & 1-i \\
            1-i & 1+i
            \end{pmatrix}

        Parameters
        ----------
        qubit : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If qubit is not an integer.
        ValueError
            If qubit is out of range.
        """
        if not isinstance(qubit, int):
            raise TypeError("The target qubit must be an integer.")
        if qubit < 0 or qubit >= self.num_qubits:
            raise ValueError(f"The target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def X(self,
          qubit:int):
        r"""
        Applies the X gate which is a Pauli-X gate. Effectively applies the unitary:

        .. math::

            X = \begin{pmatrix}
            0 & 1 \\
            1 & 0
            \end{pmatrix}

        Parameters
        ----------
        qubit : int
            The target qubit.
        
        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If qubit is not an integer.
        ValueError
            If qubit is out of range.
        """
        if not isinstance(qubit, int):
            raise TypeError("The target qubit must be an integer.")
        if qubit < 0 or qubit >= self.num_qubits:
            raise ValueError(f"The target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def ECR(self,
            control:int,
            target:int):
        r"""Applies the ECR (Echoed Cross Resonance) gate between two qubits. Effectively applies the unitary:

        .. math::
            ECR(q_0, q_1) = \frac{1}{\sqrt{2}}\begin{pmatrix}
            0 & 0 & 1 & i \\
            0 & 0 & i & 1 \\
            1 & -i & 0 & 0 \\
            -i & 1 & 0 & 0
            \end{pmatrix}

        Parameters
        ----------
        control : int
            The control qubit.
        target : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If control/target is not an integer.
        ValueError
            If control/target is out of range.
        """
        if not isinstance(control, int):
            raise TypeError("The control qubit must be an integer.")
        if not isinstance(target, int):
            raise TypeError("The target qubit must be an integer.")
        if (control < 0 or control >= self.num_qubits) or (target < 0 or target >= self.num_qubits):
            raise ValueError(f"The control or target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def RY(self,
           theta:int|float,
           qubit:int):
        r"""
        Applies the RY gate which is a rotation around the Y-axis by an angle of :math:`\theta`. Effectively applies the unitary:

        .. math::

            RY(\theta) = \begin{pmatrix}
            \cos(\theta/2) & -\sin(\theta/2) \\
            \sin(\theta/2) & \cos(\theta/2)
            \end{pmatrix}

        Parameters
        ----------
        theta : int | float
            The rotation angle.
        qubit : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If qubit is not an integer.
        ValueError
            If the qubit is out of range.
        """
        if not isinstance(theta, (int, float)):
            raise TypeError("The angle theta must be an integer or float.")
        if not isinstance(qubit, int):
            raise TypeError("The target qubit must be an integer.")
        if qubit < 0 or qubit >= self.num_qubits:
            raise ValueError(f"The target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def RX(self,
           theta:int|float,
           qubit:int):
        r"""
        Applies the RX gate which is a rotation around the X-axis by an angle of :math:`\theta`. Effectively applies the unitary:

        .. math::

            RX(\theta) = \begin{pmatrix}
            \cos(\theta/2) & -i\sin(\theta/2) \\
            -i\sin(\theta/2) & \cos(\theta/2)
            \end{pmatrix}

        Parameters
        ----------
        theta : int | float
            The rotation angle.
        qubit : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If qubit is not an integer.
        ValueError
            If the qubit is out of range.
        """
        if not isinstance(theta, (int, float)):
            raise TypeError("The angle theta must be an integer or float.")
        if not isinstance(qubit, int):
            raise TypeError("The target qubit must be an integer.")
        if qubit < 0 or qubit >= self.num_qubits:
            raise ValueError(f"The target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def Y(self,
          qubit:int):
        r"""
        Applies the Y gate which is a Pauli-Y gate. Effectively applies the unitary:

        .. math::

            Y = \begin{pmatrix}
            0 & -i \\
            i & 0
            \end{pmatrix}

        Parameters
        ----------
        qubit : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If qubit is not an integer.
        ValueError
            If the qubit is out of range.
        """
        if not isinstance(qubit, int):
            raise TypeError("The target qubit must be an integer.")
        if qubit < 0 or qubit >= self.num_qubits:
            raise ValueError(f"The target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def Z(self,
          qubit:int):
        r"""
        Applies the Z gate which is a Pauli-Z gate. Effectively applies the unitary:

        .. math::

            Z = \begin{pmatrix}
            1 & 0 \\
            0 & -1
            \end{pmatrix}

        Parameters
        ----------
        qubit : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If qubit is not an integer.
        ValueError
            If the qubit is out of range.
        """
        if not isinstance(qubit, int):
            raise TypeError("The target qubit must be an integer.")
        if qubit < 0 or qubit >= self.num_qubits:
            raise ValueError(f"The target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def H(self,
          qubit:int):
        r"""
        Applies the H gate which is a Hadamard gate. Effectively applies the unitary:

        .. math::

            H = \frac{1}{\sqrt{2}}\begin{pmatrix}
            1 & 1 \\
            1 & -1
            \end{pmatrix}

        Parameters
        ----------
        qubit : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If qubit is not an integer.
        ValueError
            If the qubit is out of range.
        """
        if not isinstance(qubit, int):
            raise TypeError("The target qubit must be an integer.")
        if qubit < 0 or qubit >= self.num_qubits:
            raise ValueError(f"The target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def CX(self,
           control:int,
           target:int):
        r"""
        Applies the CX (CNOT) gate between two qubits. Effectively applies the unitary:

        .. math::

            CX(q_0, q_1) = \begin{pmatrix}
            1 & 0 & 0 & 0 \\
            0 & 1 & 0 & 0 \\
            0 & 0 & 0 & 1 \\
            0 & 0 & 1 & 0
            \end{pmatrix}

        Parameters
        ----------
        control : int
            The control qubit.
        target : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If control/target is not an integer.
        ValueError
            If the control/target is out of range.
        """
        if not isinstance(control, int):
            raise TypeError("The control qubit must be an integer.")
        if not isinstance(target, int):
            raise TypeError("The target qubit must be an integer.")
        if (control < 0 or control >= self.num_qubits) or (target < 0 or target >= self.num_qubits):
            raise ValueError(f"The control or target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def CY(self,
           control:int,
           target:int):
        r"""
        Applies the CY gate between two qubits. Effectively applies the unitary:

        .. math::

            CY(q_0, q_1) = \begin{pmatrix}
            1 & 0 & 0 & 0 \\
            0 & 1 & 0 & 0 \\
            0 & 0 & 0 & -i \\
            0 & 0 & i & 0
            \end{pmatrix}

        Parameters
        ----------
        control : int
            The control qubit.
        target : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If control/target is not an integer.
        ValueError
            If the control/target is out of range.
        """
        if not isinstance(control, int):
            raise TypeError("The control qubit must be an integer.")
        if not isinstance(target, int):
            raise TypeError("The target qubit must be an integer.")
        if (control < 0 or control >= self.num_qubits) or (target < 0 or target >= self.num_qubits):
            raise ValueError(f"The control or target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def CZ(self,
           control:int,
           target:int):
        r"""
        Applies the CZ gate between two qubits. Effectively applies the unitary:

        .. math::

            CZ(q_0, q_1) = \begin{pmatrix}
            1 & 0 & 0 & 0 \\
            0 & 1 & 0 & 0 \\
            0 & 0 & 1 & 0 \\
            0 & 0 & 0 & -1
            \end{pmatrix}

        Parameters
        ----------
        control : int
            The control qubit.
        target : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If control/target is not an integer.
        ValueError
            If the control/target is out of range.
        """
        if not isinstance(control, int):
            raise TypeError("The control qubit must be an integer.")
        if not isinstance(target, int):
            raise TypeError("The target qubit must be an integer.")
        if (control < 0 or control >= self.num_qubits) or (target < 0 or target >= self.num_qubits):
            raise ValueError(f"The control or target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def SWAP(self,
             qubit1:int,
             qubit2:int):
        r"""
        Applies the SWAP gate between two qubits. Effectively applies the unitary:

        .. math::

            SWAP(q_0, q_1) = \begin{pmatrix}
            1 & 0 & 0 & 0 \\
            0 & 0 & 1 & 0 \\
            0 & 1 & 0 & 0 \\
            0 & 0 & 0 & 1
            \end{pmatrix}

        Parameters
        ----------
        qubit1 : int
            The first qubit.
        qubit2 : int
            The second qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If qubit1/qubit2 is not an integer.
        ValueError
            If qubit1/qubit2 is out of range.
        """
        if not isinstance(qubit1, int):
            raise TypeError("The first qubit must be an integer.")
        if not isinstance(qubit2, int):
            raise TypeError("The second qubit must be an integer.")
        if (qubit1 < 0 or qubit1 >= self.num_qubits) or (qubit2 < 0 or qubit2 >= self.num_qubits):
            raise ValueError(f"The first or second qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def CRX(self,
            theta:int|float,
            control:int,
            target:int):
        r"""
        Applies the CRX (Controlled RX) gate between two qubits. Effectively applies the unitary:

        .. math::

            CRX(\theta, q_0, q_1) = \begin{pmatrix}
            1 & 0 & 0 & 0 \\
            0 & 1 & 0 & 0 \\
            0 & 0 & \cos(\theta/2) & -i\sin(\theta/2) \\
            0 & 0 & -i\sin(\theta/2) & \cos(\theta/2)
            \end{pmatrix}

        Parameters
        ----------
        theta : int | float
            The rotation angle.
        control : int
            The control qubit.
        target : int
            The target qubit.
        
        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If control/target is not an integer.
        ValueError
            If the control/target is out of range.
        """
        if not isinstance(theta, (int, float)):
            raise TypeError("The angle theta must be an integer or float.")
        if not isinstance(control, int):
            raise TypeError("The control qubit must be an integer.")
        if not isinstance(target, int):
            raise TypeError("The target qubit must be an integer.")
        if (control < 0 or control >= self.num_qubits) or (target < 0 or target >= self.num_qubits):
            raise ValueError(f"The control or target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def CRZ(self,
            theta:int|float,
            control:int,
            target:int):
        r"""
        Applies the CRZ (Controlled RZ) gate between two qubits. Effectively applies the unitary:

        .. math::
            CRZ(\theta, q_0, q_1) = \begin{pmatrix}
            1 & 0 & 0 & 0 \\
            0 & 1 & 0 & 0 \\
            0 & 0 & \exp(-i\theta/2) & 0 \\
            0 & 0 & 0 & \exp(i\theta/2)
            \end{pmatrix}

        Parameters
        ----------
        theta : int | float
            The rotation angle.
        control : int
            The control qubit.
        target : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If control/target is not an integer.
        ValueError
            If the control/target is out of range.
        """
        if not isinstance(theta, (int, float)):
            raise TypeError("The angle theta must be an integer or float.")
        if not isinstance(control, int):
            raise TypeError("The control qubit must be an integer.")
        if not isinstance(target, int):
            raise TypeError("The target qubit must be an integer.")
        if (control < 0 or control >= self.num_qubits) or (target < 0 or target >= self.num_qubits):
            raise ValueError(f"The control or target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def CRY(self,
            theta:int|float,
            control:int,
            target:int):
        r"""
        Applies the CRY (Controlled RY) gate between two qubits. Effectively applies the unitary:

        .. math::
            CRY(\theta, q_0, q_1) = \begin{pmatrix}
            1 & 0 & 0 & 0 \\
            0 & 1 & 0 & 0 \\
            0 & 0 & \cos(\theta/2) & -\sin(\theta/2) \\
            0 & 0 & \sin(\theta/2) & \cos(\theta/2)
            \end{pmatrix}

        Parameters
        ----------
        theta : int | float
            The rotation angle.
        control : int
            The control qubit.
        target : int
            The target qubit.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If control/target is not an integer.
        ValueError
            If the control/target is out of range.
        """
        if not isinstance(theta, (int, float)):
            raise TypeError("The angle theta must be an integer or float.")
        if not isinstance(control, int):
            raise TypeError("The control qubit must be an integer.")
        if not isinstance(target, int):
            raise TypeError("The target qubit must be an integer.")#
        if (control < 0 or control >= self.num_qubits) or (target < 0 or target >= self.num_qubits):
            raise ValueError(f"The control or target qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def RZZ(self,
            theta:int|float,
            qubit1:int,
            qubit2:int):
        r"""
        Applies the RZZ Coupling Gate (Ising ZZ) :math:`ZZ(\theta)` which effectively applies the unitary:

        .. math::
            ZZ(\theta) = \begin{pmatrix}
            \exp(-i\theta/2) & 0 & 0 & 0 \\
            0 & \exp(i\theta/2) & 0 & 0 \\
            0 & 0 & \exp(i\theta/2) & 0 \\
            0 & 0 & 0 & \exp(-i\theta/2)
            \end{pmatrix}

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
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If qubit1/qubit2 is not an integer.
        ValueError
            If qubit1/qubit2 is out of range.
        """
        if not isinstance(theta, (int, float)):
            raise TypeError("The angle theta must be an integer or float.")
        if not isinstance(qubit1, int):
            raise TypeError("The first qubit must be an integer.")
        if not isinstance(qubit2, int):
            raise TypeError("The second qubit must be an integer.")
        if (qubit1 < 0 or qubit1 >= self.num_qubits) or (qubit2 < 0 or qubit2 >= self.num_qubits):
            raise ValueError(f"The first or second qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def RXX(self,
            theta:int|float,
            qubit1:int,
            qubit2:int):
        r"""
        Applies the RXX Coupling Gate (Ising XX) :math:`XX(\theta)` which effectively applies the unitary:

        .. math::
            XX(\theta) = \begin{pmatrix}
            \cos(\theta/2) & 0 & 0 & -i\sin(\theta/2) \\
            0 & \cos(\theta/2) & -i\sin(\theta/2) & 0 \\
            0 & -i\sin(\theta/2) & \cos(\theta/2) & 0 \\
            -i\sin(\theta/2) & 0 & 0 & \cos(\theta/2)
            \end{pmatrix}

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
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If qubit1/qubit2 is not an integer.
        ValueError
            If qubit1/qubit2 is out of range.
        """
        if not isinstance(theta, (int, float)):
            raise TypeError("The angle theta must be an integer or float.")
        if not isinstance(qubit1, int):
            raise TypeError("The first qubit must be an integer.")
        if not isinstance(qubit2, int):
            raise TypeError("The second qubit must be an integer.")
        if (qubit1 < 0 or qubit1 >= self.num_qubits) or (qubit2 < 0 or qubit2 >= self.num_qubits):
            raise ValueError(f"The first or second qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def RYY(self,
            theta:int|float,
            qubit1:int,
            qubit2:int):
        r"""
        Applies the RYY Coupling Gate (Ising YY) :math:`YY(\theta)` which effectively applies the unitary:

        .. math::
            YY(\theta) = \begin{pmatrix}
            \cos(\theta/2) & 0 & 0 & i\sin(\theta/2) \\
            0 & \cos(\theta/2) & -i\sin(\theta/2) & 0 \\
            0 & -i\sin(\theta/2) & \cos(\theta/2) & 0 \\
            i\sin(\theta/2) & 0 & 0 & \cos(\theta/2)
            \end{pmatrix}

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
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            - If theta is not an integer or float.
            - If qubit1/qubit2 is not an integer.
        ValueError
            If qubit1/qubit2 is out of range.
        """
        if not isinstance(theta, (int, float)):
            raise TypeError("The angle theta must be an integer or float.")
        if not isinstance(qubit1, int):
            raise TypeError("The first qubit must be an integer.")
        if not isinstance(qubit2, int):
            raise TypeError("The second qubit must be an integer.")
        if (qubit1 < 0 or qubit1 >= self.num_qubits) or (qubit2 < 0 or qubit2 >= self.num_qubits):
            raise ValueError(f"The first or second qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def apply_swap_decomposition(self,
              qubit1:int,
              qubit2:int):
        """
        Applies the native SWAP primitive between two coupled qubits, i.e. the SWAP built from the QPU's basis gates without any routing (e.g. three CZ on Heron, three ECR on Eagle). Subclasses use it to implement `SWAP` and to route two-qubit gates between qubits that are not coupled.

        Parameters
        ----------
        qubit1 : int
            The first qubit.
        qubit2 : int
            The second qubit, coupled to qubit1 in the connectivity.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            If qubit1/qubit2 is not an integer.
        ValueError
            If qubit1/qubit2 is out of range.
        """
        if not isinstance(qubit1, int):
            raise TypeError("The first qubit must be an integer.")
        if not isinstance(qubit2, int):
            raise TypeError("The second qubit must be an integer.")
        if (qubit1 < 0 or qubit1 >= self.num_qubits) or (qubit2 < 0 or qubit2 >= self.num_qubits):
            raise ValueError(f"The first or second qubit is out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        return True

    @abstractmethod
    def apply_unitary(self,
                      unitary_matrix:np.ndarray[np.complex128 | np.float64],
                      qubits:list[int]):
        """
        Applies a unitary operation to the specified qubits.

        The matrix is not decomposed into basis gates and no routing is applied: subclasses append it as a single ``["unitary", qubits, unitary_matrix]`` instruction. The first listed qubit is the most significant bit of the matrix index.

        Parameters
        ----------
        unitary_matrix : np.ndarray[np.complex128 | np.float64]
            The unitary matrix to apply, a 2-D array of shape (2**len(qubits), 2**len(qubits)).
        qubits : list[int]
            The list of qubits to which the unitary matrix will be applied. qubits[0] is the most significant bit of the matrix index.

        Returns
        -------
        bool
            True if the arguments are valid (invalid arguments raise instead). Subclasses use the base method as a validation hook; their overrides return None.

        Raises
        ------
        TypeError
            - If unitary_matrix is not a numpy ndarray.
            - If any qubit in the qubits list is not an integer or if qubits is not a list.
        ValueError
            If any qubit in the qubits list is out of range.
        IndexError
            If unitary_matrix is a 1-D array.
        NonSquareMatrixError
            If the unitary matrix is not square.
        ShapeMismatchError
            If the size of the unitary matrix is not 2**len(qubits).
        NonUnitaryMatrixError
            If the matrix is not unitary.
        """
        if not isinstance(unitary_matrix, np.ndarray):
            raise TypeError("The unitary_matrix must be a numpy ndarray.")
        if not all(isinstance(qubit, int) for qubit in qubits) or not isinstance(qubits, list):
            raise TypeError("All qubits must be integers contained in a list.")
        if any(qubit < 0 or qubit >= self.num_qubits for qubit in qubits):
            raise ValueError(f"One or more qubits are out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        if not unitary_matrix.shape[0] == unitary_matrix.shape[1]:
            raise NonSquareMatrixError("The provided matrix is not square.")
        if not unitary_matrix.shape[0] == 2**len(qubits):
            raise ShapeMismatchError("The shape of the unitary matrix does not match the state of the qubits.")
        if not np.allclose(np.eye(unitary_matrix.shape[0]), unitary_matrix.conj().T @ unitary_matrix):
            raise NonUnitaryMatrixError("The provided matrix is not unitary.")
        return True