# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module allows users to create and simulate quantum circuits with noise models based on quantum machine calibration data in a distributed memory environment using MPI. It provides methods for adding gates and executing the circuit with Monte-Carlo simulations. It considers both single and two-qubit gate errors as well as measurement errors. The functionality is similar to the `QuantumCircuit` module. It requires the compiled ``simulator_mpi`` extension module.\n

The same script runs on every MPI rank (SPMD), e.g. started with ``srun -n 4 python my_script.py``:

Example:\n
    >>> from NoisyCircuits.QuantumCircuitMPI import QuantumCircuitMPI
    >>> # my_noise_model: raw noise model dictionary, e.g. from NoisyCircuits.utils.GetNoiseModel or CreateNoiseModel (needed on every rank, only used on rank 0)
    >>> circuit = QuantumCircuitMPI(num_qubits=3, noise_model=my_noise_model, backend_qpu_type="heron", cores_per_rank=2, verbose=False)
    >>> circuit.H(0)
    >>> circuit.CX(0, 1)
    >>> circuit.CX(1, 2)
    >>> probs = circuit.execute(qubits=[0, 1, 2], num_trajectories=100) # called on all ranks; returns the array on rank 0 and None on all other ranks
    >>> if probs is not None:
    ...     print(probs.shape)
    (8,)
    >>> circuit.finalize_mpi() # called on all ranks
"""

import sys
import warnings
import numpy as np
import simulator_mpi as simulator
import os
from collections.abc import Callable
from NoisyCircuits.utils import BuildModel, Parser, compute_marginal_probs, convert_matrix_to_little_endian, basis_gate_set, QubitLayoutOptimizer, remove_couplers, INTERACTIONS, apply_readout_error
from joblib.externals.loky import get_reusable_executor
from types import TracebackType


def _launch_rank() -> int:
    """
    Returns the rank of this process as set by the launcher, read from the first of the environment variables PMIX_RANK, OMPI_COMM_WORLD_RANK and SLURM_PROCID that is set.

    Returns
    -------
    int
        The launcher rank, or 0 if none of the variables is set.
    """
    for var in ("PMIX_RANK", "OMPI_COMM_WORLD_RANK", "SLURM_PROCID"):
        if var in os.environ:
            return int(os.environ.get(var))
    return 0

def _abort_on_uncaught_exception(
        exc_type : BaseException,
        exc_value : BaseException,
        exc_traceback : TracebackType | None
) -> None:
    """
    Replacement for ``sys.excepthook`` installed by QuantumCircuitMPI. Prints the uncaught exception with the default hook, flushes stdout and stderr and aborts all MPI ranks (MPI_Abort with error code 1, if MPI is initialized and not finalized), so that the other ranks do not hang.

    Parameters
    ----------
    exc_type : type[BaseException]
        Type of the uncaught exception.
    exc_value : BaseException
        The uncaught exception.
    exc_traceback : TracebackType | None
        Traceback of the exception.
    """
    sys.__excepthook__(exc_type, exc_value, exc_traceback)
    sys.stdout.flush()
    sys.stderr.flush()
    simulator.abort_mpi(1)

class _NullDecomposition:
    """
    Stand-in gate decomposer used by QuantumCircuitMPI on all ranks other than 0. Its instruction_list is empty and every other attribute is a function that accepts any arguments and returns None, so gate calls are no-ops on these ranks.
    """
    instruction_list = []
    def __getattr__(
            self, 
            name : str
        ) -> Callable:
        """
        Returns a no-op function for any attribute name.

        Parameters
        ----------
        name : str
            Name of the attribute or method.

        Returns
        -------
        Callable
            A function that accepts any arguments and returns None.
        """
        return lambda *args, **kwargs: None


class QuantumCircuitMPI:
    r"""
    This class allows a user to create a quantum circuit with error models imported either via API or via tabulated data for any gate-based quantum hardware that uses qubits. The in-built functionalities for gate decompositions and hardware mapping is currently restricted to IBM devices (as data is relatively easy to access from public access points) but users can use self composed circuits with hardware selections by importing the quantum circuit in the OpenQASM 3.0 data format (see :meth:`read_openqasm`). Importing qiskit quantum circuits is not implemented yet.

    Only a limited set of quantum gates is available at the moment but supported gates are constantly added and updated. Gate methods (``H``, ``CX``, ``RY``, ...) are provided by the gate decomposer of the selected QPU (see :class:`NoisyCircuits.utils.Decomposition.Decomposition`).

    Parameters
    ----------
    num_qubits : int
        The number of qubits in the quantum circuit.
    noise_model : dict
        A dictionary containing the raw noise model for the quantum circuit.
    use_fractional : bool (Optional)
        A flag to determine whether to use fractional gates or not. Applicable to QPUs which allow fractional gates (Defaults to True)
    backend_qpu_type : str (Optional)
        The QPU architecture to use: a key of the registered basis gate sets (``basis_gate_set``). Built-in options are "eagle" and "heron" (IBM's Eagle and Heron QPUs). Additional QPUs can be temporarily added with :func:`NoisyCircuits.utils.GateSet.use_basis_gate_set` along with imported circuits. See tutorial about this. (Defaults to heron)
    cores_per_rank : int (Optional)
        Number of CPU cores (threads) to use in each rank, also used for building the noise model and the layout optimization on rank 0 (Defaults to 1)
    threshold : float (Optional)
        The threshold for pruning errors in the noise model (Defaults to 1e-12)
    verbose : bool (Optional)
        A flag to determine whether to print verbose outputs during the noise model construction. (Defaults to False)
    qubit_layout : str | list[int] | None (Optional)
        Physical qubits of the device used for the circuit. None uses the physical qubits 0 to num_qubits-1. A list of num_qubits distinct physical qubits maps logical qubit i to qubit_layout[i]. A string ("nearest_neighbour" or "all_to_all") selects the qubits with the qubit layout optimizer (``QubitLayoutOptimizer``). (Defaults to None)
    layout_optimization_time_limit : float (Optional)
        Time limit in seconds for the qubit layout optimizer. Only used when qubit_layout is a string. (Defaults to 60.0)
    layout_optimization_error_cutoff : float | dict | None (Optional)
        Error cutoff used by the qubit layout optimizer to exclude qubits and couplers. A float applies to the single qubit, two qubit and readout errors; a dict with the keys "single", "double" and/or "readout" sets them separately; None disables the cutoff. Values must lie in [0, 1]. Only used when qubit_layout is a string. (Defaults to 0.25)

    Raises
    ------
    TypeError
        - num_qubits must be an integer
        - noise_model must be a dictionary
        - use_fractional must be a bool
        - backend_qpu_type must be a string
        - cores_per_rank must be an integer
        - threshold must be a float
        - verbose must be a boolean.
        - qubit_layout must be a list of integers, a string or None.
        - layout_optimization_time_limit must be a float or int.
        - layout_optimization_error_cutoff must be a float, dict or None.
    ValueError
        - num_qubits must be a positive integer
        - backend_qpu_type must be one of the registered QPU architectures
        - cores_per_rank must be a positive integer
        - threshold must be between 0 and 1 (inclusive)
        - qubit_layout string must be "nearest_neighbour" or "all_to_all"; a qubit_layout list must contain num_qubits distinct non-negative qubit indices.
        - layout_optimization_time_limit must be positive.
        - layout_optimization_error_cutoff contains unknown keys or values outside [0, 1].
        - The device has fewer usable qubits than num_qubits (layout optimizer, rank 0).
        - The noise model has no data for qubits of the layout, or no data for the basis gates of the QPU (rank 0).
        - The qubits of the layout are not connected on the device (rank 0).

    Warns
    -----
    RuntimeWarning
        When a decomposition for the set QPU does not exist and must rely on an imported quantum circuit (rank 0).

    Notes
    -----
    The class follows the SPMD model: every MPI rank runs the same script with the same arguments.

    - The constructor initializes MPI (``initialize_mpi``) and replaces ``sys.excepthook`` so that an uncaught exception on any rank aborts all ranks (MPI_Abort).
    - The rank used in the constructor is read from the launcher environment (PMIX_RANK, OMPI_COMM_WORLD_RANK or SLURM_PROCID; 0 if none is set).
    - Only rank 0 builds the noise model, holds the gate decomposer and the circuit, and parses OpenQASM files. On the other ranks the noise model attributes are empty, ``qubit_layout``, ``optimal_layout`` and ``excluded_couplers`` are None, and the gate decomposer is a stand-in whose gate methods do nothing. noise_model must still be a dictionary on every rank.
    - All ranks must call :meth:`execute` (collective; the circuit and noise model are broadcast from rank 0) and finally :meth:`finalize_mpi`.
    """
    def __init__(
                self,
                num_qubits : int,
                noise_model : dict,
                use_fractional : bool = True,
                backend_qpu_type : str = "heron",
                cores_per_rank : int = 1,
                threshold : float = 1e-12,
                verbose : bool = False,
                qubit_layout : str | list[int] | None = None,
                layout_optimization_time_limit : float = 60.0,
                layout_optimization_error_cutoff : float | dict | None = 0.25
    ) -> None:
        """
        Initializes MPI and the QuantumCircuitMPI class with the specified number of qubits, noise model and other parameters (noise model and gate decomposer on rank 0 only).
        """
        if not isinstance(num_qubits, int):
            raise TypeError("num_qubits must be of type int")
        if num_qubits <= 0:
            raise ValueError("num_qubits must be a positive integer")
        if not isinstance(noise_model, dict):
            raise TypeError("noise_model must be of type dict")
        if not isinstance(use_fractional, bool):
            raise TypeError("use_fractional must be of type bool")
        if not isinstance(backend_qpu_type, str):
            raise TypeError("backend_qpu_type must be of type string")
        if backend_qpu_type.lower() not in list(basis_gate_set.keys()):
            raise ValueError("backend_qpu_type must be in {}".format(list(basis_gate_set.keys())))
        if not isinstance(cores_per_rank, int):
            raise TypeError("cores_per_rank must be of type int")
        if cores_per_rank <= 0:
            raise ValueError("cores_per_rank must be a positive integer")
        if not isinstance(threshold, float):
            raise TypeError("threshold must be of type float")
        if not (0 <= threshold <= 1):
            raise ValueError("threshold must be between 0 and 1")
        if not isinstance(verbose, bool):
            raise TypeError("verbose must be of type bool")
        if isinstance(qubit_layout, str):
            if qubit_layout not in INTERACTIONS:
                raise ValueError("qubit_layout must be one of the following allowed layout interaction: {}".format(INTERACTIONS))
        elif isinstance(qubit_layout, list):
            if any(not isinstance(qubit, int) or isinstance(qubit, bool) for qubit in qubit_layout):
                raise TypeError("Entries in qubit_layout must be integers if using a list")
            if len(qubit_layout) != num_qubits or len(set(qubit_layout)) != num_qubits or any(q < 0 for q in qubit_layout):
                raise ValueError("qubit_layout must have num_qubits distinct qubits and must be valid qubit indices")
        else:
            if qubit_layout is not None:
                raise TypeError("qubit_layout must either be a list of integers or a string.")
        if not isinstance(layout_optimization_time_limit, (float, int)):
            raise TypeError("layout_optimization_time_limit must either be a float or int")
        if layout_optimization_time_limit <= 0:
            raise ValueError("layout_optimization_time_limit must be a positive value")
        QubitLayoutOptimizer._parse_error_cutoff(layout_optimization_error_cutoff)
        self.num_qubits = num_qubits
        self.use_fractional = use_fractional
        self.qpu = backend_qpu_type
        self.cores_per_rank = cores_per_rank
        self.threshold = threshold
        self.verbose = verbose
        self.basis_gates = basis_gate_set[self.qpu]["basis_gates"]
        simulator.initialize_mpi()
        sys.excepthook = _abort_on_uncaught_exception
        self._rank = _launch_rank()
        if self._rank == 0:
            single_error, double_error, measurement_error, connectivity, qubit_coupling_map = self._build_noise_model(
                noise_model,
                qubit_layout,
                layout_optimization_time_limit,
                layout_optimization_error_cutoff
            )
            get_reusable_executor().shutdown(wait=True)
            self.single_qubit_error = {
                q : {gate : payload["qubit_channel"] for gate, payload in gates.items()} for q, gates in single_error.items()
            }
            self.two_qubit_error = {
                gate : {pair : convert_matrix_to_little_endian(payload["qubit_channel"]) for pair, payload in pairs.items()} for gate, pairs in double_error.items()
            }
            self.measurement_error = measurement_error
            self.connectivity = connectivity
            if basis_gate_set[self.qpu]["gate_decomposition"] is not None:
                self._gate_decomposition = basis_gate_set[self.qpu]["gate_decomposition"](
                    num_qubits = self.num_qubits,
                    connectivity = self.connectivity,
                    qubit_map = qubit_coupling_map,
                    use_fractional = self.use_fractional
                )
            else:
                self._gate_decomposition = None
                warnings.warn("A decomposition for the given QPU does not exist and therefore, circuit building is not possible. Please import your circuit either via a OpenQasm file or as a Qiskit object.", RuntimeWarning)
        else:
            self.single_qubit_error, self.two_qubit_error = {}, {}
            self.measurement_error, self.connectivity = None, None
            self._gate_decomposition = _NullDecomposition()
            self.qubit_layout, self.optimal_layout = None, None
            self.excluded_couplers = None
            return

    def __getattr__(
            self,
            name :str
    ) -> Callable:
        """
        Delegates unknown attributes and methods to the gate decomposer: the decomposer of the selected QPU on rank 0, the no-op stand-in on all other ranks.

        Parameters
        ----------
        name : str
            Name of the attribute or method (e.g. a gate method such as ``H`` or ``CX``, or ``instruction_list``).
        
        Returns
        -------
        Any
            The attribute of the gate decomposer. On ranks other than 0, ``instruction_list`` is empty and every other name returns a function that does nothing.

        Raises
        ------
        AttributeError
            On rank 0, if the gate decomposer has no attribute of that name or no gate decomposition exists for the selected QPU. Never raised on other ranks.
        """
        if name is not None:
            return getattr(self._gate_decomposition, name)

    def _build_noise_model(
            self,
            noise_model : dict,
            qubit_layout : str | list[int] | None,
            layout_opt_time_limit : float | None,
            layout_opt_error_cutoff : float | dict | None
    ) -> tuple[dict, dict, dict, dict, list[tuple[int, int]]]:
        """
        Method that selects the physical qubits on the hardware based on qubit requirements, error thresholds on the qubit and then maps them to logical qubits. The noise model is then built following the qubit map.

        Parameters
        ----------
        noise_model : dict
            The raw, unprocessed noise model provided as a parsable dictionary.
        qubit_layout : str | list[int] | None
            None (physical qubits 0 to num_qubits-1), a list of physical qubits on the device or one of the allowed qubit interactions ("nearest_neighbour" or "all_to_all") for the qubit layout optimizer.
        layout_opt_time_limit : float
            Maximum allocated time for qubit layout optimization.
        layout_opt_error_cutoff : float | dict | None
            Error threshold to discard qubits and/or qubit couplers.

        Returns
        -------
        tuple[dict, dict, dict, dict, list[tuple[int]]]
            The post-processed single qubit and two qubit noise models, the measurement error model, qubit layout connectivity map and the qubit coupling map.
        """
        self.optimal_layout = None
        excluded_couplers = []
        if isinstance(qubit_layout, str):
            optimizer = QubitLayoutOptimizer(
                noise_model,
                self.basis_gates,
                qubit_layout,
                layout_opt_error_cutoff
            )
            qubit_layout = optimizer.best_layout(
                self.num_qubits,
                layout_opt_time_limit,
                self.cores_per_rank
            )
            self.optimal_layout = optimizer.is_optimal
            excluded_couplers = optimizer.excluded_couplers
        modeller = BuildModel(
            noise_model,
            self.num_qubits,
            self.cores_per_rank,
            self.threshold,
            self.basis_gates,
            self.verbose,
            qubit_layout
        )
        single_error, double_error, measurement_error, connectivity = modeller.build_qubit_gate_model()
        qubit_coupling_map = modeller.qubit_coupling_map
        self.qubit_layout = list(modeller.use_qubits)
        physical_to_logical_map = {
            p : i for i,p in enumerate(self.qubit_layout)
        }
        self.excluded_couplers = [
            (physical_to_logical_map[a], physical_to_logical_map[b]) for a, b in excluded_couplers if a in physical_to_logical_map and b in physical_to_logical_map
        ]
        if self.excluded_couplers:
            connectivity, qubit_coupling_map = remove_couplers(connectivity, qubit_coupling_map, self.excluded_couplers)
        if self.verbose:
            print("Qubit Layout (logical qubit -> physical qubit): {}".format(self.qubit_layout))
        return single_error, double_error, measurement_error, connectivity, qubit_coupling_map

    def refresh(self) -> None:
        """
        Clear the quantum circuit instructions
        """
        try:
            self._gate_decomposition.instruction_list = []
        except:
            try:
                self.instruction_list = []
            except:
                print("No instruction list found for given decomposition. Please import a circuit.")

    def _check_gates_in_noise_model(
            self,
            instruction_list : list[str, tuple[int], float | np.ndarray]
    ) -> None:
        """
        Helper method to check if the gates used in the imported quantum circuit are supported by the noise model.

        Parameters
        ----------
        instruction_list : list[str, tuple[int], float | np.ndarray]
            Instructions to build the quantum circuit for simulation with gate name, qubit indices and parameters retreived from an OpenQASM File.
        
        Raises
        ------
        ValueError
            If any gates or qubit pairs in qubit couplers used in the quantum circuit are not supported by the noise model.
        """
        problems = []
        for gate, qubits, _ in instruction_list:
            if any(q < 0 or q >= self.num_qubits for q in qubits):
                problems.append(
                    "Gate - {}, Qubit index (or indices) {} out of range.".format(gate, qubits)
                )
            elif gate == "unitary":
                continue
            elif qubits[0] == qubits[1]:
                if gate not in self.single_qubit_error.get(qubits[0], {}):
                    problems.append(
                        "Gate {} not found in single qubit noise model for qubit {}.".format(gate, qubits[0])
                    )
            elif gate not in self.two_qubit_error:
                problems.append(
                    "Gate {} not found in two qubit noise model for all qubit pairs".format(gate)
                )
            elif tuple(qubits) not in self.two_qubit_error.get(gate, {}):
                if tuple(qubits[::-1]) in self.two_qubit_error.get(gate, {}):
                    problems.append(
                        "Gate {} on qubit pair {} has a device directionality of {}".format(gate, tuple(qubits), tuple(qubits[::-1]))
                    )
                else:
                    problems.append(
                        "Gate {} on qubit pair {} has no noise model".format(gate, tuple(qubits))
                    )
        if problems:
            print_cutoff = "\n ....... And {} more problems found!".format(len(problems) - 10) if len(problems) > 10 else ""
            raise ValueError("Imported Circuit cannot be simulated with the given noise model and additional device parameters.\n " + " \n ".join(problems[:10]) + print_cutoff)

    def read_openqasm(
            self,
            file_path : str,
            append_to_circuit : bool = False
    ) -> None:
        """
        Reads an OpenQASM 3.0 file and adds the required instructions to build the quantum circuit. Only rank 0 parses the file; on the other ranks the call does nothing (the instructions are broadcast in :meth:`execute`). The file must only use the basis gates of the selected QPU. Physical qubits ``$p`` in the file are mapped to the logical qubit ``qubit_layout.index(p)``.

        Parameters
        ----------
        file_path : str
            The path to the OpenQASM 3.0 file.
        append_to_circuit : bool (Optional)
            If True, the imported instructions are appended to the existing circuit. If False, the circuit must be empty. (Defaults to False)

        Raises
        ------
        FileNotFoundError
            If the file does not exist (rank 0).
        TypeError
            If append_to_circuit is not a boolean (rank 0).
        NotAnEmptyCircuitError
            If the circuit already contains instructions and append_to_circuit is False (rank 0).
        ValueError
            - If the file contains unsupported statements or gates outside the basis gates of the QPU (rank 0).
            - If a physical qubit in the file is not part of qubit_layout (rank 0).
            - If a gate or qubit coupler is not covered by the noise model, or a qubit index is out of range (rank 0).
        """
        container = self._gate_decomposition if self._gate_decomposition is not None else self
        if self._rank == 0:
            parser = Parser(
                file_path,
                list(getattr(container, "instruction_list", [])),
                append_to_circuit,
                self.basis_gates,
                self.qubit_layout
            )
            instruction_list = parser.parse()
            self._check_gates_in_noise_model(instruction_list)
            container.instruction_list = instruction_list

    def read_from_qiskit(self):
        """
        Placeholder for importing a qiskit quantum circuit. Not implemented yet.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError()

    def execute(
            self,
            qubits : list[int] = None,
            num_trajectories : int = 100
    ) -> np.ndarray[np.float64]:
        """
        Simulate the quantum circuit using the MCWF method in an MPI environment. This is a collective call that all ranks must make with the same arguments. The circuit and the noise model are broadcast from rank 0, the trajectories are split evenly across the ranks, and each rank runs its share in groups using cores_per_rank threads. The results are summed on rank 0 and averaged over num_trajectories.

        Parameters
        ----------
        qubits : list[int] (Optional)
            A list of distinct qubit indices that are to be measured; the order of the list does not matter. (Defaults to None, in which case all qubits are measured)
        num_trajectories : int (Optional)
            The total number of Monte-Carlo trajectories to run over all ranks, at most 65535. (Defaults to 100)
        
        Returns
        -------
        np.ndarray[np.float64] | None
            On rank 0: the joint probability distribution of length 2**len(qubits) over the measured qubits in sorted order, big-endian (the lowest measured qubit index is the most significant bit), with the readout error applied. None on all other ranks.

        Raises
        ------
        TypeError
            - qubits must be a list of integers
            - num_trajectories must be an integer.
        ValueError
            - All measured qubits must be in the range 0 to num_qubits-1.
            - qubits must not contain duplicates.
            - num_trajectories must be a positive integer.
            - num_trajectories must not exceed 65535.

        Warns
        -----
        UserWarning
            num_trajectories is lower than 50.
        """
        if qubits is None:
            qubits = list(range(self.num_qubits))
        if not isinstance(qubits, list) or any(not isinstance(q, int) for q in qubits):
            raise TypeError("qubits must be a list of integers")
        if any((q < 0 or q >= self.num_qubits) for q in qubits):
            raise ValueError(f"One or more of the qubits are out of range. The valid range is 0 to ·{self.num_qubits-1}")
        if len(set(qubits)) != len(qubits):
            raise ValueError("Found duplicate qubit entries in measurable qubits.")
        if not isinstance(num_trajectories, int):
            raise TypeError("num_trajectories must be of type int")
        if num_trajectories <= 0:
            raise ValueError("num_trajectories must be a positive integer.")
        if num_trajectories < 50:
            warnings.warn("The specified number of trajectories might not be sufficient to produce high-fidelity with a density matrix simulation.")
        if num_trajectories > (1 << 16) - 1:
            raise ValueError("Got a higher number of trajectories than feasible. Maximum number of allowed trajectories: {}".format(((1 << 16) - 1)))
        rank = simulator.get_mpi_rank()
        output_array = simulator.simulate_circuit(
            self.instruction_list,
            self.single_qubit_error,
            self.two_qubit_error,
            self.num_qubits,
            num_trajectories,
            self.cores_per_rank
        )
        if rank == 0:
            if len(qubits) < self.num_qubits:
                output_array = compute_marginal_probs(
                    output_array,
                    [q for q in range(self.num_qubits) if q not in qubits]
                )
            apply_readout_error(
                output_array,
                self.measurement_error,
                qubits,
                self.cores_per_rank
            )
            output_array = output_array.reshape([2] * len(qubits)).transpose(list(range(len(qubits)))[::-1]).reshape(-1)
            return output_array

    def finalize_mpi(self) -> None:
        """
        Finalizes MPI (barrier on all ranks, then MPI_Finalize; repeated calls do nothing). Must be called on all ranks at the end of the script.
        """
        simulator.finalize_mpi()