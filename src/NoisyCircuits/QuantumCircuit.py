# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module allows users to create and simulate quantum circuits with noise models based on quantum machine calibration data. It provides methods for adding gates, executing the circuit with Monte-Carlo simulations, and visualizing the circuit. It considers both single and two-qubit gate errors as well as measurement errors.\n

Example:\n
    >>> from NoisyCircuits.QuantumCircuit import QuantumCircuit
    >>> # my_noise_model: raw noise model dictionary, e.g. from NoisyCircuits.utils.GetNoiseModel or CreateNoiseModel
    >>> circuit = QuantumCircuit(num_qubits=3, noise_model=my_noise_model, backend_qpu_type="heron", use_fractional=True, sim_backend="custom", threshold=1e-8, verbose=False) # basis gates and gate decomposition come from backend_qpu_type (here: the Heron QPU)
    >>> circuit.H(0)
    >>> circuit.CX(0, 1)
    >>> circuit.CX(1, 2)
    >>> probs = circuit.run_with_density_matrix(qubits=[0, 1, 2]) # density matrix solver, noisy probabilities incl. readout error
    >>> probs.shape
    (8,)
    >>> probs = circuit.execute(qubits=[0, 1, 2], num_trajectories=100, num_cores=2) # Monte-Carlo wavefunction method, noisy probabilities incl. readout error
    >>> probs = circuit.run_pure_state(qubits=[0, 1, 2], num_cores=2, return_statevector=False) # noiseless probabilities, approx. [0.5, 0, 0, 0, 0, 0, 0, 0.5]
    >>> state = circuit.run_pure_state(qubits=[0, 1, 2], num_cores=2, return_statevector=True) # noiseless statevector (8 amplitudes, |000> and |111> with magnitude 1/sqrt(2), up to a global phase)
    >>> circuit.shutdown() # stops Ray (only started for the pennylane, qiskit and qulacs backends)

All results are ordered big-endian over the sorted measured qubits: the lowest qubit index is the most significant bit.
"""

import numpy as np
from NoisyCircuits.utils.BuildQubitGateModel import BuildModel
from NoisyCircuits.utils.EagleDecomposition import EagleDecomposition
from NoisyCircuits.utils.HeronDecomposition import HeronDecomposition
from NoisyCircuits.utils import Parser
from NoisyCircuits.utils.solvers import load_solver
from NoisyCircuits.utils import compute_marginal_probs, convert_matrix_to_little_endian, basis_gate_set, QubitLayoutOptimizer, remove_couplers, INTERACTIONS, apply_readout_error
import ray
import gc
import os
from collections.abc import Callable
import warnings
from joblib.externals.loky import get_reusable_executor

warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning)


class QuantumCircuit:
    r"""
    This class allows a user to create a quantum circuit with error model from IBM machines (or an available CSV data file with the machine calibration data) where selected gates (both parameterized and non-parameterized) are implemented as methods. The gate decomposition uses the basis gates of the IBM Eagle (:math:`\sqrt{X}`, :math:`X`, :math:`R_Z(\theta)` and :math:`ECR`) / Heron (:math:`\sqrt{X}`, :math:`X`, :math:`R_Z(\theta)`, :math:`R_X(\theta)`, :math:`CZ` and :math:`RZZ(\theta)`) QPUs. Circuits can also be read from OpenQASM 3.0 files (see :meth:`read_openqasm`); such a file must only use the basis gates of the selected QPU. Other QPUs and basis gate sets are registered with :func:`NoisyCircuits.utils.GateSet.use_basis_gate_set` (see Notes).

    Currently, it is only possible to apply a limited selection of single and two-qubit gates to the circuit simulation (except when imported via OpenQasm). Gate methods (``H``, ``CX``, ``RY``, ...) are provided by the gate decomposer of the selected QPU; for a full list of supported gates, please refer to the :class:`NoisyCircuits.utils.Decomposition.Decomposition` class documentation.

    Parameters
    -----------
    num_qubits : int
        The number of qubits in the quantum circuit.
    noise_model : dict
        A dictionary containing the raw noise model for the quantum circuit.
    backend_qpu_type : str
        The QPU architecture to use: a key of the registered basis gate sets (``basis_gate_set``), compared case-insensitively. Built-in options are "eagle" and "heron". (Defaults to heron)
    use_fractional : bool
        A flag to determine whether to use fractional gates or not. Applicable to QPUs which allow fractional gates (Defaults to True)
    sim_backend : str
        The simulation backend to use for propagating the quantum circuit. Supported options are custom, pennylane, qiskit and qulacs, compared case-insensitively. (Defaults to custom)
    threshold : float
        The threshold for pruning errors in the noise model. (Defaults to 1e-12)
    verbose : bool
        Whether to print verbose output during the noise model construction. (Defaults to True)
    qubit_layout : str | list[int] | None
        Physical qubits of the device used for the circuit. None uses the physical qubits 0 to num_qubits-1. A list of num_qubits distinct physical qubits maps logical qubit i to qubit_layout[i]. A string ("nearest_neighbour" or "all_to_all") selects the qubits with the qubit layout optimizer (``QubitLayoutOptimizer``). (Defaults to None)
    layout_optimization_time_limit : float
        Time limit in seconds for the qubit layout optimizer. Only used when qubit_layout is a string. (Defaults to 60.0)
    layout_optimization_error_cutoff : float | dict | None
        Error cutoff used by the qubit layout optimizer to exclude qubits and couplers. A float applies to the single qubit, two qubit and readout errors; a dict with the keys "single", "double" and/or "readout" sets them separately; None disables the cutoff. Values must lie in [0, 1]. Only used when qubit_layout is a string. (Defaults to 0.25)

    Attributes
    ----------
    qubit_layout : list[int]
        Physical qubit of the device for each logical qubit (logical qubit i is qubit_layout[i]).
    optimal_layout : bool | None
        Whether the qubit layout optimizer completed its search (True) or stopped at the time limit (False). None when qubit_layout was not given as a string.
    excluded_couplers : list[tuple[int, int]]
        Couplers between logical qubits that were excluded by the error cutoff of the layout optimizer and removed from the connectivity. Empty when qubit_layout was not given as a string.
    measurement_error : dict
        Readout error model of each logical qubit.
    connectivity : dict
        Connectivity map of the logical qubits used for routing two qubit gates.

    Raises
    -------
    TypeError
        - num_qubits must be an integer.
        - noise_model must be a dictionary.
        - backend_qpu_type must be a string.
        - use_fractional must be a boolean.
        - sim_backend must be a string.
        - threshold must be a float.
        - verbose must be a boolean.
        - qubit_layout must be a list of integers, a string or None.
        - layout_optimization_time_limit must be a float or int.
        - layout_optimization_error_cutoff must be a float, dict or None.
    ValueError
        - num_qubits must be a positive integer.
        - backend_qpu_type must be one of the registered QPU architectures.
        - sim_backend must be one of the supported simulation backends.
        - threshold must be between 0 and 1 (exclusive).
        - qubit_layout string must be "nearest_neighbour" or "all_to_all"; a qubit_layout list must contain num_qubits distinct non-negative qubit indices.
        - layout_optimization_time_limit must be positive.
        - layout_optimization_error_cutoff contains unknown keys or values outside [0, 1].
        - The device has fewer usable qubits than num_qubits (layout optimizer).
        - The noise model has no data for qubits of the layout, or no data for the basis gates of the QPU.
        - The qubits of the layout are not connected on the device.

    Warns
    -----
    RuntimeWarning
        When no gate decomposition exists for the selected QPU. Gate methods are then unavailable and the circuit must be imported with :meth:`read_openqasm`.

    Notes
    -----
    - To use a different QPU, register its basis gates (and optionally a gate decomposition class) with the context manager :func:`NoisyCircuits.utils.GateSet.use_basis_gate_set`, e.g. ``use_basis_gate_set({"my_qpu": {"basis_gates": [["x", "sx", "rz"], ["cz"]], "gate_decomposition": None}})``, and create the circuit inside the ``with`` block with ``backend_qpu_type="my_qpu"`` (lower-case key).
    - Changing ``basis_gates`` after construction does not rebuild the noise model or the gate decomposer.
    """
    available_sim_backends = ["custom", "pennylane", "qiskit", "qulacs"]

    def __init__(
                self, 
                num_qubits : int,
                noise_model : dict,
                backend_qpu_type : str = "heron",
                use_fractional : bool = True,
                sim_backend : str = "custom",
                threshold : float = 1e-12,
                verbose : bool = True,
                qubit_layout : str | list[int] | None = None,
                layout_optimization_time_limit : float = 60.0,
                layout_optimization_error_cutoff : float | dict | None = 0.25
            )->None:
        """
        Initializes the QuantumCircuit: validates the arguments, selects the qubit layout, builds the noise model and creates the gate decomposer of the selected QPU.
        """
        if not isinstance(num_qubits, int):
            raise TypeError("num_qubits must be an integer.")
        if num_qubits < 1:
            raise ValueError("num_qubits must be a positive integer.")
        if not isinstance(noise_model, dict):
            raise TypeError("noise_model must be a dictionary.")
        if not isinstance(backend_qpu_type, str):
            raise TypeError("backend_qpu_type must be a string.")
        if backend_qpu_type.lower() not in basis_gate_set:
            raise ValueError(f"backend_qpu_type must be one of {list(basis_gate_set.keys())}.")
        if not isinstance(sim_backend, str):
            raise TypeError("sim_backend must be a string.")
        if sim_backend.lower() not in QuantumCircuit.available_sim_backends:
            raise ValueError(f"sim_backend must be one of {QuantumCircuit.available_sim_backends}.")
        if not isinstance(threshold, float):
            raise TypeError("threshold must be a float.")
        if threshold <= 0 or threshold >= 1:
            raise ValueError("threshold must be between 0 and 1 (exclusive).")
        if not isinstance(verbose, bool):
            raise TypeError("verbose must be a boolean.")
        if not isinstance(use_fractional, bool):
            raise TypeError("use_fractional must be a boolean.")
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
        self.qpu = backend_qpu_type.lower()
        self.threshold = threshold
        self.verbose = verbose
        self._sim_backend = None
        self.solver = None
        self.sim_backend = sim_backend.lower()
        self._basis_gates = basis_gate_set[self.qpu]["basis_gates"]
        self.basis_gates = self._basis_gates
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
        if self.sim_backend not in ["pennylane"]:
            self.two_qubit_error = {
                gate : {pair : convert_matrix_to_little_endian(payload["qubit_channel"]) for pair, payload in pairs.items()} for gate, pairs in double_error.items()
            }
        else:
            self.two_qubit_error = {
                gate : {pair : payload["qubit_channel"] for pair, payload in pairs.items()} for gate, pairs in double_error.items()
            }
        self.measurement_error = measurement_error
        self.connectivity = connectivity
        if basis_gate_set[self.qpu]["gate_decomposition"] is not None:
            self._gate_decomposer = basis_gate_set[self.qpu]["gate_decomposition"](
                num_qubits = self.num_qubits,
                connectivity = self.connectivity,
                qubit_map = qubit_coupling_map,
                use_fractional = use_fractional
            )
        else:
            self._gate_decomposer = None
            warnings.warn("A decomposition for the given QPU does not exist and therefore, circuit building is not possible. Please import your circuit either via a OpenQasm file or as a Qiskit object.", RuntimeWarning)        
        self._ray_initialized = False

    @property
    def sim_backend(self)->str:
        """
        Getter for the _sim_backend attribute

        Returns
        --------
        str
            The name of the current simulation backend.
        """
        return self._sim_backend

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
                Maximum allocated time in seconds for qubit layout optimization.
            layout_opt_error_cutoff : float | dict | None
                Error threshold to discard qubits and/or qubit couplers during qubit layout optimization.
    
            Returns
            -------
            tuple[dict, dict, dict, dict, list[tuple[int, int]]]
                The post-processed single qubit and two qubit noise models, the measurement error model, qubit layout connectivity map and the qubit coupling map, all in logical qubit indices.

            Notes
            -----
            Sets the attributes ``optimal_layout``, ``qubit_layout`` and ``excluded_couplers``. Excluded couplers are removed from the returned connectivity map and coupling map.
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
                    min(8, max(1, self.num_qubits // 4)) if self.num_qubits > 8 else 1
                )
                self.optimal_layout = optimizer.is_optimal
                excluded_couplers = optimizer.excluded_couplers
            modeller = BuildModel(
                noise_model,
                self.num_qubits,
                max(1, len(os.sched_getaffinity(0)) // 2),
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
    
    @sim_backend.setter
    def sim_backend(self,
                    backend:str)->None:
        """
        Setter for the _sim_backend attribute; loads the solver module of the selected backend. If the backend is already selected, a message is printed and nothing changes.

        Parameters
        -----------
        backend : str
            The name of the simulation backend to use. Supported options are "custom", "pennylane", "qiskit" and "qulacs".
        
        Raises
        -------
        TypeError 
            Raised when backend is not a string
        ValueError
            Raised when the specified backend is not available.
        """
        if not isinstance(backend, str):
            raise TypeError("Specified backend must of type string")
        if backend not in QuantumCircuit.available_sim_backends:
            raise ValueError(f"Specified backend {backend} is not available. Choose from {QuantumCircuit.available_sim_backends}.")
        if backend == self._sim_backend:
            print("Backend already in use.")
            return
        new_solver = load_solver(backend)
        self.solver = new_solver
        self._sim_backend = backend

    def __getattr__(self, 
                    name: str
                    ) -> Callable:
        """
        Delegates unknown attributes and methods to the gate decomposer of the selected QPU (e.g. the gate methods ``H``, ``CX`` and the ``instruction_list``).

        Parameters
        ----------
        name : str
            Name of the attribute or method.

        Returns
        -------
        Any
            The attribute of the gate decomposer: a gate method or another attribute such as ``instruction_list``.

        Raises
        ------
        AttributeError
            If the gate decomposer has no attribute of that name, or no gate decomposer exists for the selected QPU.
        """
        if name is not None:
            return getattr(self._gate_decomposer, name)
        
    @property
    def basis_gates(self)->list[list[str]]:
        """
        Getter for the basis gates attribute.

        Returns
        -------
        list[list[str]]
            The list of basis gates supported by the simulator in the format [[single_qubit_gates], [two_qubit_gates]].
        """
        return self._basis_gates
    
    @basis_gates.setter
    def basis_gates(self,
                    basis_gates:list[list[str]]
                    )->None:
        """
        Setter for the basis gates attribute.

        Parameters
        ----------
        basis_gates : list[list[str]]
            The list of basis gates supported by the simulator in the format [[single_qubit_gates], [two_qubit_gates]].
        
        Raises
        ------
        TypeError
            If basis_gates is not a list of lists of strings.

        Notes
        -----
        Setting the basis gates after construction does not rebuild the noise model or the gate decomposer.
        """
        if not isinstance(basis_gates, list) or any(not isinstance(sublist, list) for sublist in basis_gates) or any(not all(isinstance(gate, str) for gate in sublist) for sublist in self.basis_gates):
            raise TypeError("basis_gates must be a list of lists of strings.")
        self._basis_gates = basis_gates

    def refresh(self):
        """
        Resets the quantum circuit by clearing the instruction list.
        """
        self._gate_decomposer.instruction_list = []

    def _check_gates_in_noise_model(
            self,
            instruction_list : list[str, tuple[int], float | np.ndarray]
        ) -> None:
        """
        Private helper method to check if the gates used in the quantum circuit are supported by the noise model. Raises a ValueError if any unsupported gates are found.

        Parameters
        ----------
        instruction_list : list[str, tuple[int], float | np.ndarray]
            Instructions to build the quantum circuit for simulation with gate name, qubit indices and parameters (a float, or the matrix of a "unitary" instruction) retrieved from an OpenQASM File.

        Raises
        ------
        ValueError
            - If any qubit index is outside 0 to num_qubits-1.
            - If any gates or qubit pairs in qubit couplers used in the quantum circuit are not supported by the noise model.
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
        

    def read_openqasm(self,
                    file_path:str,
                    append_to_circuit:bool=False
                    ) -> None:
        """
        Reads an OpenQASM 3.0 file and adds the required instructions to build the quantum circuit. The file must only use the basis gates of the selected QPU. Physical qubits ``$p`` in the file are mapped to the logical qubit ``qubit_layout.index(p)``.

        Parameters
        ----------
        file_path : str
            The path to the OpenQASM 3.0 file.
        append_to_circuit : bool, optional
            If True, the imported instructions are appended to the existing circuit. If False, the circuit must be empty. Defaults to False.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        TypeError
            If append_to_circuit is not a boolean.
        NotAnEmptyCircuitError
            If the circuit already contains instructions and append_to_circuit is False.
        ValueError
            - If the file contains unsupported statements or gates outside the basis gates of the QPU.
            - If a physical qubit in the file is not part of qubit_layout.
            - If a gate or qubit coupler is not covered by the noise model, or a qubit index is out of range.
        """
        container = self._gate_decomposer if self._gate_decomposer is not None else self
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
        raise NotImplementedError    
    
    def _initialize_ray(self,
                        num_cores:int
                        )->None:
        """
        Initializes the Ray parallel execution environment.

        Parameters
        -----------
        num_cores : int
            The number of CPU cores to use for parallel execution.
        """
        ray.init(num_cpus=num_cores, ignore_reinit_error=True, log_to_driver=False)
        single_qubit_noise_array_ref = ray.put(np.array(list(self.single_qubit_error.items())))
        two_qubit_noise_array_ref = ray.put(np.array(list(self.two_qubit_error.items())))
        self.workers = [
            self.solver.RemoteExecutor.remote(
                num_qubits = self.num_qubits,
                single_qubit_noise = single_qubit_noise_array_ref,
                two_qubit_noise = two_qubit_noise_array_ref
            ) for _ in range(num_cores)
        ]
        self._ray_initialized = True

    def execute(self,
                qubits:list[int]=None,
                num_trajectories:int=100,
                num_cores:int=-1,
                seed_offset:int=0
                )->np.ndarray[np.float64]:
        """
        Executes the quantum circuit simulation using the Monte-Carlo Wavefunction method.

        Parameters
        -----------
        qubits : list[int], optional
            List of qubits to be measured. If None, all qubits will be measured. The order of the list does not matter.
        num_trajectories : int, optional
            The total number of trajectories to run (at most 65535). Defaults to 100.
        num_cores : int, optional
            The number of CPU cores to use for parallel execution. If -1 or larger than the number of CPU cores (os.cpu_count()), half of all CPU cores is used. Defaults to -1.
        seed_offset : int
            Offset value added to each seed such that a trajectories used seed is base_seed + offset + t (Defaults to 0)
        
        Returns
        --------
        np.ndarray[np.float64]
            Joint probability distribution of length 2**len(qubits) over the measured qubits in sorted order, big-endian (the lowest measured qubit index is the most significant bit), with the readout error applied.

        Raises
        -------
        TypeError
            - Raised when qubits is not a list of integers.
            - Raised when num_trajectories is not an integer.
            - Raised when num_cores is not an integer.
            - Raised when seed_offset is not an integer.
        ValueError
            - Raised when qubits contains invalid qubit indices.
            - Raised when there are no instructions in the circuit to execute.
            - Raised when num_trajectories is not a positive integer.
            - Raised when num_trajectories exceeds 65535.
            - Raised when num_cores is not a positive integer or -1.
            - Raised when seed_offset is lesser than 0 or exceeds 65535.

        Notes
        -----
        This method is designed for shared memory parallel execution. In case where the RAM requirements for running a single trajectory are very high or single threaded execution is too long, users may consider :meth:`NoisyCircuits.QuantumCircuitMPI.QuantumCircuitMPI.execute`, which is specifically designed for distributed memory systems (eg. HPC clusters).
        """
        if qubits is None:
            qubits = list(range(self.num_qubits))
        if not isinstance(qubits, list) or any(not isinstance(q, int) for q in qubits):
            raise TypeError("Qubits must be a list of integers.")
        if any((qubit < 0 or qubit >= self.num_qubits) for qubit in qubits):
            raise ValueError(f"One or more qubits are out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        if self.instruction_list == []:
            raise ValueError("No instructions in the circuit to execute.")
        if not isinstance(num_trajectories, int):
            raise TypeError("num_trajectories must be an integer.")
        if num_trajectories < 1:
            raise ValueError("num_trajectories must be a positive integer.")
        if not isinstance(num_cores, int):
            raise TypeError("num_cores must be an integer.")
        if num_cores < 1 and num_cores != -1:
            raise ValueError("num_cores must be a positive integer or -1 for all available cores.")
        if num_cores == -1 or num_cores > os.cpu_count():
            print(f"Utilizing half of all available CPU cores: {os.cpu_count() // 2} cores.")
            num_cores = os.cpu_count() // 2
        if num_trajectories > (1 << 16) - 1:
            raise ValueError("Got a higher number of trajectories than feasible. Maximum number of allowed trajectories: {}".format(((1 << 16) - 1)))
        if not isinstance(seed_offset, int):
            raise TypeError("seed_offset must be an integer")
        if seed_offset < 0 or seed_offset > (1 << 16) - 1:
            raise ValueError("seed_offset is {}, expected a value between 0 and {}".format(seed_offset, (1 << 16) - 1))
        if self.sim_backend == "custom":
            solver = self.solver.RemoteExecutor(
                num_qubits = self.num_qubits,
                single_qubit_noise = self.single_qubit_error,
                two_qubit_noise = self.two_qubit_error,
                num_cores = num_cores
            )
            probs = solver.run(
                num_trajectories = num_trajectories,
                instruction_list = self.instruction_list,
                seed_offset = seed_offset
            )
        else:
            if not self._ray_initialized:
                self._initialize_ray(num_cores = num_cores)
            reset_probs = [
                self.workers[i].reset.remote() for i in range(num_cores)
            ]
            futures = [
                self.workers[traj_id % num_cores].run.remote(traj_id, self.instruction_list, seed_offset) for traj_id in range(num_trajectories)
            ]
            prob_chunks = [
                ray.get(self.workers[i].get.remote()) for i in range(num_cores)
            ]
            probs = np.sum(prob_chunks, axis=0) / num_trajectories
        if self.sim_backend == "pennylane":
            probs = probs.reshape([2]*self.num_qubits).transpose(list(range(self.num_qubits))[::-1]).reshape(-1)
        if len(qubits) < self.num_qubits:
            probs = compute_marginal_probs(probs, [q for q in range(self.num_qubits) if q not in qubits])
        probs = apply_readout_error(
            probs,
            self.measurement_error,
            qubits,
            num_cores
        )
        probs = probs.reshape([2]*len(qubits)).transpose(list(range(len(qubits)))[::-1]).reshape(-1)
        return probs

    def run_with_density_matrix(self, 
                                qubits:list[int],
                                num_cores:int=1
                                )->np.ndarray[np.float64]:
        """
        Runs the quantum circuit with the density matrix solver.

        Parameters
        -----------
        qubits : list[int]
            List of qubits to be measured.
        num_cores : int
            The number of CPU cores to use for parallel execution. Defaults to 1.

        Returns
        --------
        np.ndarray[np.float64]
            Joint probability distribution of length 2**len(qubits) over the measured qubits in sorted order, big-endian (the lowest measured qubit index is the most significant bit), with the readout error applied.

        Raises
        -------
        TypeError
            - Raised when qubits is not a list of integers.
            - Raised when num_cores is not an integer.
        ValueError
            - Raised when qubits contains invalid qubit indices.
            - Raised when there are no instructions in the circuit to execute.
            - Raised when num_cores is not a positive integer or exceeds the number of available CPU cores.
        """
        if not isinstance(qubits, list) or any(not isinstance(q, int) for q in qubits):
            raise TypeError("Qubits must be a list of integers.")
        if self.instruction_list == []:
            raise ValueError("No instructions in the circuit to execute.")
        if any((qubit < 0 or qubit >= self.num_qubits) for qubit in qubits):
            raise ValueError(f"One or more qubits are out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        if not isinstance(num_cores, int):
            raise TypeError("num_cores must be an integer.")
        if num_cores < 1 or num_cores > os.cpu_count():
            raise ValueError("num_cores must be a positive integer between 1 and the number of available CPU cores.")
        density_matrix_solver = self.solver.DensityMatrixSolver(
            num_qubits = self.num_qubits,
            single_qubit_noise = self.single_qubit_error,
            two_qubit_noise = self.two_qubit_error,
            instruction_list = self.instruction_list,
            num_cores = num_cores
        )
        probs = density_matrix_solver.solve(qubits=sorted(qubits))
        if self.sim_backend == "pennylane":
            probs = probs.reshape([2]*len(qubits)).transpose(list(range(len(qubits)))[::-1]).reshape(-1)
        probs = apply_readout_error(
            probs,
            self.measurement_error,
            qubits,
            num_cores
        )
        probs = probs.reshape([2]*len(qubits)).transpose(list(range(len(qubits)))[::-1]).reshape(-1)
        return probs

    def run_pure_state(self, 
                       qubits:list[int],
                       num_cores:int=1,
                       return_statevector:bool=False
                    )->np.ndarray[np.float64] | np.ndarray[np.complex128]:
        """
        Runs the quantum circuit with the pure state solver. The simulation is noiseless: no gate noise and no readout error is applied.

        Parameters
        -----------
        qubits : list[int]
            List of qubits to be measured. Required, but ignored when return_statevector is True.
        num_cores : int
            The number of CPU cores to use for parallel execution. Defaults to 1.
        return_statevector : bool
            Whether to return the final statevector instead of the probabilities. Defaults to False.

        Returns
        --------
        np.ndarray[np.float64] | np.ndarray[np.complex128]
            If return_statevector is False, the noiseless joint probability distribution of length 2**len(qubits) over the measured qubits in sorted order. If return_statevector is True, the final statevector of all qubits (length 2**num_qubits). Both are big-endian (the lowest qubit index is the most significant bit).

        Raises
        -------
        TypeError
            - Raised when qubits is not a list of integers.
            - Raised when num_cores is not an integer.
            - Raised when return_statevector is not a boolean.
        ValueError
            - Raised when qubits contains invalid qubit indices.
            - Raised when there are no instructions in the circuit to execute.
            - Raised when num_cores is not a positive integer or exceeds the number of available CPU cores.

        Notes
        ------
        If return_statevector is set to True, the function will return the final statevector of the quantum circuit instead of the probabilities. In this case, the qubits argument will be ignored and the statevector for all qubits will be returned.
        """
        if not isinstance(return_statevector, bool):
            raise TypeError("return_statevector must be a boolean.")
        if not return_statevector:
            if not isinstance(qubits, list) or any(not isinstance(q, int) for q in qubits):
                raise TypeError("qubits must be a list of integers.")
            if any((qubit < 0 or qubit >= self.num_qubits) for qubit in qubits):
                raise ValueError(f"One or more qubits are out of range. The valid range is from 0 to {self.num_qubits - 1}.")
        if not isinstance(num_cores, int):
            raise TypeError("num_cores must be an integer.")
        if self.instruction_list == []:
            raise ValueError("No instructions in the circuit to execute.")
        if num_cores < 1 or num_cores > os.cpu_count():
            raise ValueError("num_cores must be a positive integer between 1 and the number of available CPU cores.")
        pure_state_solver = self.solver.PureStateSolver(
            num_qubits = self.num_qubits,
            instruction_list = self.instruction_list,
            num_cores = num_cores,
            return_statevector = return_statevector
        )
        if return_statevector:
            output = pure_state_solver.solve()
            qubits = list(range(self.num_qubits))
        else:
            output = pure_state_solver.solve()
        if len(qubits) < self.num_qubits:
            if self._sim_backend in ["pennylane"]:
                output = output.reshape([2]*self.num_qubits).transpose(list(range(self.num_qubits))[::-1]).reshape(-1)
            output = compute_marginal_probs(output, [q for q in range(self.num_qubits) if q not in qubits])
        if self._sim_backend in ["pennylane"] and len(qubits) == self.num_qubits:
            return output
        output = output.reshape([2]*len(qubits)).transpose(list(range(len(qubits)))[::-1]).reshape(-1)
        return output

    def draw_circuit(self,
                     style:str="mpl")->None:
        """
        Draws the quantum circuit.

        Parameters
        -----------
        style : str, optional 
            The style of the drawing, either 'mpl' for matplotlib or 'text' for text-based representation. Defaults to 'mpl'.
        
        Raises
        -------
        TypeError: 
            - If style is not a string.
        ValueError: 
            - If style is not one of ['mpl', 'text'].
            - If there are no instructions in the circuit to draw.
        KeyError:
            - If the circuit contains a gate without a drawing rule (supported: x, sx, rz, rx, cz, ecr, rzz and unitary).
        """
        if not isinstance(style, str):
            raise TypeError("Style must be a string.")
        if style.lower() not in ["mpl", "text"]:
            raise ValueError("Style must be one of ['mpl', 'text'].")
        if self.instruction_list == []:
            raise ValueError("No instructions in the circuit to draw.")
        from qiskit import QuantumCircuit as QiskitQuantumCircuit
        import matplotlib.pyplot as plt
        circuit = QiskitQuantumCircuit(self.num_qubits)
        instruction_map = {
            "x": lambda q, p: circuit.x(q[0]),
            "sx": lambda q, p: circuit.sx(q[0]),
            "rz": lambda q, p: circuit.rz(p, q[0]),
            "rx": lambda q, p: circuit.rx(p, q[0]),
            "cz": lambda q, p: circuit.cz(q[0], q[1]),
            "ecr": lambda q, p: circuit.ecr(q[0], q[1]),
            "rzz": lambda q, p: circuit.rzz(p, q[0], q[1]),
            "unitary": lambda q, p: circuit.unitary(p, q)
        }
        for gate_name, qubit_index, parameters in self.instruction_list:
            instruction_map[gate_name](qubit_index, parameters)
        if style.lower() == "mpl":
            circuit.draw(output="mpl")
            plt.show()
        else:
            print(circuit.draw())
        del circuit
        gc.collect()
    
    def shutdown(self):
        """
        Shuts down the Ray parallel execution environment.
        """
        ray.shutdown()
        self._ray_initialized = False