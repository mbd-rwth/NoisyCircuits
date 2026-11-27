# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module selects a simulation backend for the QuantumCircuit module. Each backend is a subpackage of NoisyCircuits.utils (custom, qiskit, qulacs, pennylane) that provides the classes PureStateSolver, DensityMatrixSolver and RemoteExecutor with the same constructor arguments, so QuantumCircuit can switch backends without changing its own code.

Example:
    >>> from NoisyCircuits.utils.solvers import load_solver
    >>> solver = load_solver("custom")
    >>> solver.__name__
    'NoisyCircuits.utils.custom'
"""
import importlib
from types import ModuleType
from typing import Literal


SolverName = Literal["pennylane", "qulacs", "qiskit", "custom"]

def load_solver(name: SolverName)->ModuleType:
    """
    Imports and returns the backend module with the given name.

    Parameters
    ----------
    name : str
        Name of the simulation backend. Supported names are "custom", "qiskit", "qulacs" and "pennylane".

    Returns
    -------
    ModuleType
        The module ``NoisyCircuits.utils.<name>``, which provides the classes PureStateSolver, DensityMatrixSolver and RemoteExecutor.

    Raises
    ------
    ImportError
        - If the backend module cannot be imported, e.g. because the simulator package it needs is not installed or the C++ extension has not been built. The original error is attached as ``__cause__``.
    """
    try:
        return importlib.import_module(f"NoisyCircuits.utils.{name}")
    except ImportError as e:
        raise ImportError(f"Failed to load {name} backend. Ensure dependencies are installed in the environment.") from e