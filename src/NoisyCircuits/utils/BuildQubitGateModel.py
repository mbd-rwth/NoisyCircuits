# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module allows users to generate the noise operators (Kraus channels) for single qubit and two qubit gates from a Qiskit noise model dictionary (e.g. obtained from the calibration data of IBM Hardware) using the class BuildModel.

The module allows users to filter out noise terms whose probability of occurrence is below a user-defined threshold (the remaining probabilities are renormalised). The outputs of the module are the Kraus channels for the single and two qubit basis gates, the readout (measurement) error matrix of each qubit and the connectivity map of the selected qubits.

The connectivity map is created from the qubit pairs that have two qubit basis gate errors in the noise model. It is undirected (each qubit lists all its neighbours); the directed pairs of the noise model are kept in the attribute ``qubit_coupling_map``. When a qubit layout (a list of physical qubits) is given, all outputs are relabelled to the logical indices 0..n-1 in the order of the layout. An example usage is as follows:

Example:
    >>> from NoisyCircuits.utils.BuildQubitGateModel import BuildModel
    >>> model = BuildModel(noise_model=noise_model, num_qubits=num_qubits, num_cores=2, threshold=1e-6, basis_gates=[["x", "sx", "rz"], ["ecr"]], verbose=True)
    >>> single_qubit_noise, two_qubit_noise, measurement_noise, connectivity = model.build_qubit_gate_model()

Additionally, it needs to be noted that the QuantumCircuit module automatically builds the noise model without the user requiring to call this in the script.
"""

import numpy as np
from collections import defaultdict
import logging
from joblib import Parallel, delayed
from NoisyCircuits.utils.QubitOptimizer import select_and_relabel, connected_components
from os import cpu_count

def _map_instruction_qubits(instrs, gate_qubits)->list:
    """
    Maps the qubits in the instructions to the specified gate qubits.

    Parameters
    ----------
    instrs : list
        List of instructions (dictionaries with a "qubits" entry) to map.
    gate_qubits : list[int]
        The physical qubits of the gate; the local qubit index i in an instruction is replaced by gate_qubits[i].

    Returns
    -------
    list
        List of copies of the instructions with the mapped qubits.
    """
    mapped = []
    for inst in instrs:
        mapped_inst = inst.copy()
        mapped_inst["qubits"] = [gate_qubits[q] for q in inst["qubits"]]
        mapped.append(mapped_inst)
    return mapped

def _extract_kraus(instrs)->list:
    """
    Extracts the Kraus operators from the instructions.

    Parameters
    ----------
    instrs : list
        List of instructions to extract Kraus operators from.

    Returns
    -------
    list
        List of Kraus operators, or None if not found.
    """
    for inst in instrs:
        if inst["name"] == "kraus":
            ops_list = [
                np.array([[complex(*e) for e in row] for row in matrix])
                for matrix in inst["params"]
            ]
            ops_list = [op.astype(np.complex128) for op in ops_list]
            return ops_list
    return None

def _ensure_ctpt(kraus_ops:list)->bool:
    """
    Checks whether the given Kraus operators form a CPTP map, i.e. whether the sum of K^dagger K equals the identity (within np.allclose tolerance). The operators are not modified.

    Parameters
    ----------
    kraus_ops : list
        List of Kraus operators (np.ndarray of equal shape) to check.

    Returns
    -------
    bool
        True if the Kraus operators form a CPTP map, False otherwise.
    """
    mat = np.zeros(kraus_ops[0].shape, dtype=np.complex128)
    for op in kraus_ops:
        mat += np.dot(op.conj().T, op)
    return np.allclose(mat, np.eye(mat.shape[0], dtype=np.complex128))

def _drop_errors(probabilities : list,
                instructions : list,
                kraus : list,
                threshold : float
            ) -> tuple[list, list]:
    """
    Filters out errors based on a probability threshold for single qubit error models. Terms with a probability below the threshold are dropped and the remaining probabilities are renormalised to sum to 1.

    Parameters
    ----------
    probabilities : list
        List of error probabilities.
    instructions : list
        List of error instructions.
    kraus : list
        List of Kraus operator sets of each instruction.
    threshold : float
        Probability threshold for filtering (terms with probability >= threshold are kept).

    Returns
    -------
    tuple[list, list, list]
        Filtered and renormalised probabilities (list[float]), the filtered instructions (list[str]) and the filtered Kraus operator sets.
    """
    probs = np.array(probabilities)
    instrs = np.array(instructions)
    mask = probs >= threshold
    filtered_probs = probs[mask]
    filtered_instrs = instrs[mask]
    filtered_kraus_instrs = [k  for k, keep in zip(kraus, mask) if keep]
    filtered_probs /= np.sum(filtered_probs)
    filtered_instrs = list(map(str, filtered_instrs))
    filtered_probs = list(map(float, filtered_probs))
    return filtered_probs, filtered_instrs, filtered_kraus_instrs

def _convert_op_to_ctpt(ops:list[np.ndarray],
                        scale:float)->list[np.ndarray]:
    """
    Helper method that multiplies each operator by a scaling factor, used to weight the Kraus operators of an error term by the square root of its probability.

    Parameters
    ----------
    ops : list[np.ndarray]
        List of operators to scale.
    scale : float
        Scaling factor to apply, the square root of the probability.

    Returns
    -------
    list[np.ndarray]
        List of the scaled operators.
    """
    out = [scale * op for op in ops]
    return out

def _apply_operation(op:list[np.ndarray],
                    operation_list:list[np.ndarray])->list[np.ndarray]:
    """
    Helper method to apply noise operators to a given operator.

    Parameters
    ----------
    op : list[np.ndarray]
        List of operators to apply noise to.
    operation_list : list[np.ndarray]
        List of noise operators to apply.
    
    Returns
    -------
    list[np.ndarray]
        List of resulting operators after applying noise.
    """
    ops = [np.dot(operator, o) for operator in operation_list for o in op]
    return ops
    
def _apply_local_kraus_channels(op_list:list[np.ndarray],
                                kraus_ops:list[np.ndarray])->list[np.ndarray]:
    """
    Helper method to apply local Kraus channels to a given operator.

    Parameters
    ----------
    op_list : list[np.ndarray]
        List of operators to apply noise to.
    kraus_ops : list[np.ndarray]
        List of Kraus operators to apply.
    
    Returns
    -------
    list[np.ndarray]
        List of resulting operators after applying Kraus channels.
    """
    op_list = [np.dot(kraus_op, op) for op in op_list for kraus_op in kraus_ops]
    return op_list

def _post_process_single_qubit_errors_single_qubit(qubit_errors:dict,
                                                    qubit_index:int,
                                                    num_qubits:int,
                                                    threshold:float,
                                                    instruction_map:dict,
                                                )->dict:
    """
    Method that post-processes the single-qubit errors for a single qubit on a single core. For every gate, each error term is turned into its Kraus operators (product of the instructions of the term, scaled by the square root of its probability) and all terms are collected into one Kraus channel.

    Parameters
    ----------
    qubit_errors : dict
        The dictionary of single-qubit errors for a specific qubit, of the form {gate: {"instructions": list[str], "probabilities": list[float], "kraus": list}} where each instruction is a "-"-joined chain of instruction names (e.g. "x-kraus").
    qubit_index : int
        The index of the qubit being processed (used in the error message).
    num_qubits : int
        Total number of qubits (not used).
    threshold : float
        Threshold for dropping errors: terms with a probability below it are dropped and the rest renormalised. If None, no terms are dropped.
    instruction_map : dict
        Map of instruction names to their matrix representations.

    Returns
    -------
    dict
        Dictionary {gate: {"qubit_channel": list[np.ndarray]}} with the 2x2 Kraus operators of each gate of the qubit.

    Raises
    ------
    ValueError
        If the processed Kraus operators of a gate do not form a CPTP map.
    AssertionError
        If the threshold filters out all error terms of a gate (the remaining probabilities cannot sum to 1).
    KeyError
        If an error term contains an unsupported instruction name (supported: id, x, y, z, reset, kraus).
    """
    operator_function_map = {
        "id" : lambda x, k_ops: _apply_operation(x, [instruction_map["id"]]),
        "x" : lambda x, k_ops: _apply_operation(x, [instruction_map["x"]]),
        "y" : lambda x, k_ops: _apply_operation(x, [instruction_map["y"]]),
        "z" : lambda x, k_ops: _apply_operation(x, [instruction_map["z"]]),
        "reset" : lambda x, k_ops: _apply_operation(x, [instruction_map["K0"], instruction_map["K1"]]),
        "kraus" : lambda x, k_ops: _apply_local_kraus_channels(x, next(k_ops))
    }
    qubit_errors_processed = {}
    for gate in qubit_errors.keys():
        instructions = qubit_errors[gate]["instructions"]
        probabilities = qubit_errors[gate]["probabilities"]
        kraus_ops = qubit_errors[gate]["kraus"]
        if threshold is not None:
            probabilities, instructions, kraus_ops = _drop_errors(
                                                        probabilities, 
                                                        instructions,
                                                        kraus_ops,
                                                        threshold
                                                    )
            assert len(probabilities) == len(instructions), "Probabilities and instructions must have the same length after filtering."
            assert np.allclose(np.sum(probabilities), 1), "Filtered probabilities must sum to 1."
        operators = []
        for instr, prob, kraus_term in zip(instructions, probabilities, kraus_ops):
            instruction = instr.split("-")
            kraus_term = iter(kraus_term)
            op = [np.eye(2, dtype=np.complex128)]
            for name in instruction:
                op = operator_function_map[name](op, kraus_term)
            operators.extend(_convert_op_to_ctpt(op, np.sqrt(prob)))
        if not _ensure_ctpt(operators):
            raise ValueError(f"Processed Kraus operators for qubit {qubit_index} do not form a CPTP map.")
        qubit_errors_processed[gate] = {
            "qubit_channel": operators
        }
    return qubit_errors_processed

def _two_qubit_instruction_to_operator(
        instruction : dict,
        qpair : tuple[int],
        instruction_map : dict
) -> list[np.ndarray]:
    """
    Function to convert a noise instruction to the 4x4 noise operators of a two qubit quantum gate. The input follows Qiskit's little-endian convention of the noise dict (Pauli labels and two qubit Kraus matrices); the output is big-endian in the order of qpair, i.e. qpair[0] is the most significant qubit of the 4x4 matrices. Single qubit instructions are embedded with the identity on the other qubit of the pair.

    Parameters
    ----------
    instruction : dict
        Noise instruction as a dictionary with qubits mapped to the hardware qubits.
    qpair : tuple[int]
        The qubits on which the two qubit gate acts.
    instruction_map : dict
        Map of instruction name to operator.

    Returns
    -------
    list[np.ndarray]
        List of 4x4 operators for the instruction.

    Raises
    ------
    ValueError
        If the instruction is not supported (supported: pauli, two qubit kraus and the single qubit instructions kraus, reset, id, x, y, z).
    """
    name = instruction["name"]
    qubits = instruction["qubits"]
    identity = instruction_map["id"]
    embed = lambda op, q: np.kron(op, identity) if q == qpair[0] else np.kron(identity, op)
    if name == "pauli":
        label = instruction["params"][0]
        op = np.eye(4, dtype=np.complex128)
        for i, q in enumerate(qubits):
            op = np.dot(embed(instruction_map[label[len(label) - 1 - i].lower()], q), op)
        return[op]
    if name == "kraus" and len(qubits) == 2:
        kraus_ops = _extract_kraus([instruction])
        if tuple(qubits) == tuple(qpair):
            swap = np.eye(4, dtype=np.complex128)[[0, 2, 1, 3]]
            kraus_ops = [np.dot(swap, np.dot(op, swap)) for op in kraus_ops]
        return kraus_ops
    if len(qubits) != 1:
        raise ValueError("Noise instruction {} on qubits {} is not supported for two-qubit gate errors".format(name, qubits))
    if name == "kraus":
        local_ops = _extract_kraus([instruction])
    elif name == "reset":
        local_ops = [instruction_map["K0"], instruction_map["K1"]]
    elif name in ("id", "x", "y", "z"):
        local_ops = [instruction_map[name]]
    else:
        raise ValueError("Noise instruction {} on qubits {} is not supported for the two-qubit gate errors".format(name, qubits))
    return [embed(op, qubits[0]) for op in local_ops]

def _get_two_qubit_gate_noise_operators_single_pair(
        qpair : tuple[int],
        error_data : dict,
        instruction_map : dict
) -> dict:
    """
    Function to post-process and retrieve the error operators of a two qubit gate for a single qubit pair. The probabilities are renormalised to sum to 1; each error term is turned into its Kraus operators (product of the operators of its instructions, scaled by the square root of its probability) and all terms are collected into one Kraus channel.

    Parameters
    ----------
    qpair : tuple[int]
        Tuple of the two qubits in the qubit coupler gate pair.
    error_data : dict
        Dictionary {"instructions": list[list[dict]], "probabilities": list[float]} containing the error terms of the gate on this pair.
    instruction_map : dict
        Map of instruction name to operator.

    Returns
    -------
    dict
        Dictionary {"qubit_channel": list[np.ndarray]} with the 4x4 Kraus operators of the pair, with qpair[0] as the most significant qubit.

    Raises
    ------
    ValueError
        - If the processed error operators do not form a CPTP map.
        - If an error term contains an unsupported instruction (raised by _two_qubit_instruction_to_operator).
    """
    probabilities = np.array(error_data["probabilities"], dtype=np.float64)
    probabilities /= np.sum(probabilities)
    error_ops = []
    for term, prob in zip(error_data["instructions"], probabilities):
        term_ops = [np.eye(4, dtype=np.complex128)]
        for instruction in term:
            term_ops = _apply_local_kraus_channels(
                term_ops,
                _two_qubit_instruction_to_operator(
                    instruction,
                    qpair,
                    instruction_map
                )
            )
        error_ops.extend(_convert_op_to_ctpt(term_ops, np.sqrt(prob)))
    if not _ensure_ctpt(error_ops):
        raise ValueError("Kraus Operators from noise instruction for qubit pair {} are not CPTP.".format(qpair))
    two_qubit_gate_error_operators = {
        "qubit_channel" : error_ops
    }
    return two_qubit_gate_error_operators



class BuildModel:
    """
    Class that generates the noise operators (Kraus channels) for each gate on each qubit from the noise model.

    Parameters
    ----------
    noise_model : dict
        The noise model to use. Provided as a JSON-ised Qiskit noise model dictionary (with an "errors" list).
    num_qubits : int
        The number of qubits in the model.
    num_cores : int, optional
        The number of cores to use for parallel processing. Defaults to 2.
    threshold : float, optional
        The probability threshold for the noise terms, in the range [0, 1]: terms with a probability below it are dropped and the remaining probabilities are renormalised. Defaults to 1e-12.
    basis_gates : list[list[str]]
        List of basis gates as [single qubit gate names, two qubit gate names], using the gate names of the noise model. Required: the default None raises a ValueError.
    verbose : bool, optional
        Flag to indicate whether logging is required or not. Defaults to True.
    qubit_layout : list[int] | None, optional
        The physical qubits of the device to use, of length num_qubits; physical qubit qubit_layout[i] becomes logical qubit i in the outputs of build_qubit_gate_model. Defaults to None, which uses the physical qubits 0..num_qubits-1.

    Attributes
    ----------
    use_qubits : list[int]
        The physical qubits used (qubit_layout, or 0..num_qubits-1 if no layout is given).
    qubit_coupling_map : list[tuple[int, int]]
        The directed qubit pairs (as given in the noise model) that have errors for a two qubit basis gate, with one entry per gate and pair. Empty until build_qubit_gate_model is called, which fills it and relabels it to logical indices when a qubit layout is used.

    Raises
    ------
    TypeError
        - If noise_model is not a dictionary or num_qubits is not an integer.
        - If num_cores is not an integer.
        - If threshold is not a float or int.
        - If basis_gates is not a list of lists of strings.
        - If verbose is not a boolean.
        - If qubit_layout is not a list of integers.
    ValueError
        - If num_qubits is not a positive integer or threshold is not between 0 and 1.
        - If num_cores is not a positive integer, or greater than the number of available CPU cores.
        - If basis_gates is None.
        - If qubit_layout does not contain exactly num_qubits entries, contains duplicate entries or negative indices.
    """
    def __init__(self,
                 noise_model : dict,
                 num_qubits : int,
                 num_cores : int=2,
                 threshold : float=1e-12,
                 basis_gates : list[list[str]]=None,
                 verbose : bool = True,
                 qubit_layout : list[int] | None = None
            ) -> None:
        """
        Initializes the BuildModel with the noise model and the build settings, and validates the inputs.
        """
        if not isinstance(noise_model, dict):
            raise TypeError("Noise model must be a dictionary.")
        if not isinstance(num_qubits, int):
            raise TypeError("Number of qubits must be an integer.")
        if num_qubits <= 0:
            raise ValueError("Number of qubits must be a positive integer.")
        if not isinstance(num_cores, int):
            raise TypeError("Number of cores must be an integer.")
        if num_cores <= 0 or num_cores > cpu_count():
            raise ValueError("Number of cores must be a positive integer and less than or equal to the number of available CPU cores.")
        if not isinstance(threshold, (float, int)):
            raise TypeError("Threshold must be a float or int.")
        if threshold < 0 or threshold > 1:
            raise ValueError("Threshold must be between 0 and 1.")
        if basis_gates is None:
            raise ValueError("Basis gates must be provided as a list of lists of strings.")
        if basis_gates and not all(isinstance(bg, list) and all(isinstance(g, str) for g in bg) for bg in basis_gates):
            raise TypeError("Basis gates must be a list of lists of strings.")
        if not isinstance(verbose, bool):
            raise TypeError("Verbose flag must be a boolean.")
        if qubit_layout is not None:
            if not isinstance(qubit_layout, list) or any(not isinstance(qubit, int) or isinstance(qubit, bool) for qubit in qubit_layout):
                raise TypeError("qubit_layout must be of type list[int]")
            if len(qubit_layout) != num_qubits:
                raise ValueError("qubit_layout must contain exactly {} qubits".format(num_qubits))
            if len(set(qubit_layout)) != len(qubit_layout):
                raise ValueError("qubit_layout cannot contain duplicate entries")
            if any(qubit < 0 for qubit in qubit_layout):
                raise ValueError("qubits in qubit_layout must have indices greater than equal to 0")
        self.noise_model = noise_model
        self.num_qubits = num_qubits
        self.use_qubits = qubit_layout if qubit_layout is not None else list(range(num_qubits))
        self.threshold = threshold
        self.basis_gates = basis_gates
        self.num_cores = num_cores
        self.qubit_coupling_map = []
        self.verbose = verbose
        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.handlers:
            self.logger.addHandler(logging.StreamHandler())
        if self.verbose:
            self.logger.setLevel(logging.INFO)
        else:
            self.logger.setLevel(logging.WARNING)
    
    def _extract_single_qubit_qerrors(self,
                                    data:list,
                                    target_ops:list[str],
                                    allowed_qubits:list[int]
                                )->dict:
        """
        Extracts single-qubit quantum errors for the specified gates and qubits.

        Parameters
        ----------
        data : list
            List of Noise model entries from Qiskit JSON.
        target_ops : list[str]
            Gate operations to include.
        allowed_qubits : list[int]
            Qubits to include in output.

        Returns
        -------
        dict
            Nested dictionary of format: single_qubit_instructions[q][op] = {instructions, probabilities, kraus}
        """
        allowed_qubits = set(allowed_qubits)
        result = defaultdict(lambda: defaultdict(lambda: {
            "instructions" : [],
            "probabilities": [],
            "kraus" : []
        }))

        for entry in data:
            if entry.get("type") != "qerror":
                continue
            if not any(op in target_ops for op in entry.get("operations", [])):
                continue
            operations = entry["operations"]
            probabilities = entry["probabilities"]
            instruction_list = entry["instructions"]
            gate_qubits_list = entry.get("gate_qubits", [None])
            for op in operations:
                if op not in target_ops:
                    continue
                for gate_qubits in gate_qubits_list:
                    for prob, instrs in zip(probabilities, instruction_list):
                        if gate_qubits is None:
                            mapped_instrs = instrs
                            qubits = sorted(set(q for g in instrs for q in g["qubits"]))
                        else:
                            mapped_instrs = _map_instruction_qubits(instrs, gate_qubits)
                            qubits = sorted(set(q for g in mapped_instrs for q in g["qubits"]))
                        if len(qubits) != 1 or qubits[0] not in allowed_qubits:
                            continue
                        q = qubits[0]
                        instr_names = "-".join(g["name"] for g in mapped_instrs)
                        result[q][op]["instructions"].append(instr_names)
                        result[q][op]["probabilities"].append(prob)
                        result[q][op]["kraus"].append(
                            [_extract_kraus([g]) for g in mapped_instrs if g["name"] == "kraus"]
                        )
        return dict(result)
    
    def _extract_two_qubit_errors(self,
                           data:list, 
                           allowed_qubits:list[int],
                           basis_gates:list[str])->dict:
        """
        Extracts the errors of all two qubit basis gates from the noise model data, for the qubit pairs whose qubits are both in allowed_qubits. Each such pair is also appended to self.qubit_coupling_map (as the directed pair given in the noise model).

        Parameters
        ----------
        data : list
            List of Noise model entries from Qiskit JSON.
        allowed_qubits : list[int]
            List of allowed qubits.
        basis_gates : list[str]
            List of two qubit basis gates to consider.

        Returns
        -------
        dict
            Nested dictionary {gate: {(q0, q1): [{"instructions": list[dict], "probability": float}, ...]}} with one entry per gate in basis_gates (empty if the noise model has no errors for it) and the instruction qubits mapped to the hardware qubits.
        """
        allowed_qubits = set(allowed_qubits)
        two_qubit_errors = {}
        for basis_gate in basis_gates:
            two_qubit_errors[basis_gate] = defaultdict(list)
        for entry in data:
            if entry.get("type") != "qerror":
                continue
            two_qubit_operator = entry.get("operations", [None])[0]
            if two_qubit_operator not in basis_gates:
                continue
            probabilities = entry["probabilities"]
            instructions_list = entry["instructions"]
            gate_qubits_list = entry.get("gate_qubits", [None])
            for gate_qubits in gate_qubits_list:
                if len(gate_qubits) != 2 or not set(gate_qubits).issubset(allowed_qubits):
                    continue
                self.qubit_coupling_map.append(tuple(gate_qubits))
                qpair = tuple(gate_qubits)
                for prob, instrs in zip(probabilities, instructions_list):
                    mapped_instrs = _map_instruction_qubits(instrs, gate_qubits)
                    kraus = _extract_kraus(mapped_instrs)
                    two_qubit_errors[two_qubit_operator][qpair].append({
                        "instructions" : mapped_instrs,
                        "probability" : prob
                    })
        for basis_gate in basis_gates:
            two_qubit_errors[basis_gate] = dict(two_qubit_errors[basis_gate])
        return two_qubit_errors        
      
    def _initialize_noise_maps(self)->None:
        """
        Helper method to initialize the instruction map (self.instruction_map: instruction name to 2x2 matrix, including the reset operators K0 and K1) used for processing noise instructions.
        """
        self.instruction_map = {
            "id" : np.array([[1, 0], [0, 1]], dtype=np.complex128),
            "x" : np.array([[0, 1], [1, 0]], dtype=np.complex128),
            "y" : np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
            "z" : np.array([[1, 0], [0, -1]], dtype=np.complex128),
            "K0" : np.array([[1, 0], [0, 0]], dtype=np.complex128),
            "K1" : np.array([[0, 1], [0, 0]], dtype=np.complex128),
            "i": np.array([[1, 0], [0, 1]], dtype=np.complex128),
        }

    def _post_process_single_qubit_errors(self,
                                         single_qubit_errors:dict,
                                         basis_gates:list
                                        )->dict:
        """
        Post-processes the single-qubit errors (in parallel over the qubits) to create, for every qubit in self.use_qubits, the Kraus channel of each single qubit basis gate that can be directly applied without further processing. Qubits or gates without error data in the noise model get a noiseless channel [identity, zero matrix]; a warning is logged for qubits that have no single qubit gate errors at all.

        Parameters
        ----------
        single_qubit_errors : dict
            The dictionary of single-qubit errors extracted from the noise model.
        basis_gates : list
            List of single qubit basis gate names.

        Returns
        -------
        dict
            Dictionary {qubit: {gate: {"qubit_channel": list[np.ndarray]}}} with the 2x2 Kraus operators, keyed by physical qubit.
        """
        no_noise_qubit_channel = [np.eye(2, dtype=np.complex128), np.zeros((2,2), dtype=np.complex128)]
        single_qubit_errors_processed = {}
        qubits = list(self.use_qubits)
        missing = [q for q in qubits if q not in single_qubit_errors]
        if missing:
            self.logger.warning("No single qubit gate errors found for qubits {} (Treated as noiseless)".format(missing))
        qubit_error_dicts = Parallel(n_jobs = self.num_cores)(
            delayed(_post_process_single_qubit_errors_single_qubit)(
                single_qubit_errors.get(q, {}), q, self.num_qubits, self.threshold, self.instruction_map
            ) for q in qubits
        )
        for q, qubit_error_dict in zip(qubits, qubit_error_dicts):
            for gates in basis_gates:
                if gates not in qubit_error_dict:
                    qubit_error_dict[gates] = {
                        "qubit_channel" : no_noise_qubit_channel
                    }
            single_qubit_errors_processed[q] = qubit_error_dict
        return single_qubit_errors_processed

    def _post_process_two_qubit_errors(self,
                                two_qubit_errors:dict,
                                threshold:float=1e-12
                            )->dict:
        """
        Post-processes the errors of all two qubit basis gates: drops the error terms with a probability below the threshold and collects the remaining instructions and probabilities for each qubit pair. Pairs without remaining terms are left out. The probabilities are not renormalised here (this is done in _get_two_qubit_gate_noise_operators).

        Parameters
        ----------
        two_qubit_errors : dict
            The two-qubit gate errors to process, as returned by _extract_two_qubit_errors.
        threshold : float, optional
            The probability threshold for filtering errors. Defaults to 1e-12.

        Returns
        -------
        dict
            Dictionary {gate: {(q0, q1): {"instructions": list[list[dict]], "probabilities": list[float]}}}.
        """
        processed_errors = {}
        self.logger.info("Processing two-qubit gate errors.")
        for two_qubit_gate in two_qubit_errors.keys():
            gate_error_processed = {}
            for qpair, error_list in two_qubit_errors[two_qubit_gate].items():
                instructions = []
                probabilities = []
                filter_count = 0
                total_count = len(error_list)
                for error_entry in error_list:
                    prob = error_entry["probability"]
                    if prob < threshold:
                        filter_count += 1
                        continue
                    probabilities.append(prob)
                    instructions.append(error_entry["instructions"])
                if instructions:
                    gate_error_processed[qpair] = {
                        "instructions" : instructions,
                        "probabilities" : probabilities
                    }
                    self.logger.info(f"Qubit pair {qpair}: {len(instructions)}/{total_count} errors above threshold ({filter_count} filtered out)")
            processed_errors[two_qubit_gate] = gate_error_processed
        self.logger.info("Two Qubit Gate errors processed.")
        return processed_errors

    def _extract_kraus_op(self,
                          kraus_op_list:list
                        )->list[np.ndarray[np.complex128]]:
        """
        Helper method to extract Kraus operators from a list of Kraus operator instructions.

        Parameters
        ----------
        kraus_op_list : list
            List of Kraus operator instructions to extract.
        
        Returns
        -------
        list[np.ndarray[np.complex128]]
            List of Kraus operators as numpy arrays of complex128 type.
        """
        ops_list = [
                np.array([[complex(*e) for e in row] for row in matrix])
                for matrix in kraus_op_list
            ]
        ops_list = [op.astype(np.complex128) for op in ops_list]
        return ops_list
        
    def _get_two_qubit_gate_noise_operators(self, 
                                           two_qubit_gate_errors:dict
                                        )->dict:
        """
        Constructs the Error Operators for the two-qubit gates from the processed error instructions (in parallel over the qubit pairs). The probabilities of each pair are renormalised to sum to 1.

        Parameters
        ----------
        two_qubit_gate_errors : dict
            The processed two-qubit gate errors, as returned by _post_process_two_qubit_errors.

        Returns
        -------
        dict
            Dictionary {gate: {(q0, q1): {"qubit_channel": list[np.ndarray]}}} with the 4x4 Kraus operators of each pair, with q0 as the most significant qubit.
        """
        two_qubit_gate_error_operators = {}
        use_cores = min(self.num_cores, self.num_qubits-1)
        use_cores = 1 if use_cores < 1 else use_cores
        for two_qubit_gate in two_qubit_gate_errors.keys():
            two_qubit_gate_error_operators[two_qubit_gate] = {}
            pair_operators_list = Parallel(n_jobs=use_cores)(delayed(_get_two_qubit_gate_noise_operators_single_pair)(
                                                        qpair,
                                                        two_qubit_gate_errors[two_qubit_gate][qpair],
                                                        self.instruction_map
                                                    ) for qpair in two_qubit_gate_errors[two_qubit_gate].keys())
            for qpair, operators in zip(two_qubit_gate_errors[two_qubit_gate].keys(), pair_operators_list):
                two_qubit_gate_error_operators[two_qubit_gate][qpair] = operators                
        return two_qubit_gate_error_operators

    def _create_connectivity_map(self, 
                                 two_qubit_gate_error_instructions:dict, 
                                 use_qubits:list
                                )->dict:
        """
        Creates a connectivity map from Two Qubit Gate error instructions showing which qubits are connected. Two qubits are connected if any two qubit basis gate (self.basis_gates[1]) has errors for the pair in either direction.

        Parameters
        ----------
        two_qubit_gate_error_instructions : dict
            Dictionary of Two Qubit Gate error instructions keyed by gate name, then by qubit pair (q0, q1).
        use_qubits : list
            List of qubits being used in the system.

        Returns
        -------
        dict
            Symmetric connectivity map {qubit: [neighbouring qubits]} with an entry (possibly empty) for every qubit in use_qubits.
        """
        connectivity_map = {qubit: [] for qubit in use_qubits}

        for coupling_gate in self.basis_gates[1]:
            for qubit_pair in two_qubit_gate_error_instructions.get(coupling_gate, {}).keys():
                if isinstance(qubit_pair, tuple) and len(qubit_pair) == 2:
                    q0, q1 = qubit_pair
                    if q0 in use_qubits and q1 in use_qubits:
                        if q1 not in connectivity_map[q0]:
                            connectivity_map[q0].append(q1)
                        if q0 not in connectivity_map[q1]:
                            connectivity_map[q1].append(q0)
        
        return connectivity_map

    def _fill_missing_coupler_error(
            self,
            two_qubit_gate_error_instructions : dict,
            connectivity_map : dict
    ) -> dict:
        """
        Method that adds a noisefree channel for two qubit basis gates on connected qubit pairs that have no error data.

        Parameters
        ----------
        two_qubit_gate_error_instructions : dict
            A dictionary containing the error channels for two qubit basis gates
        connectivity_map : dict
            Connectivity map showing which qubits are connected to each other

        Returns
        -------
        dict
            Updated dictionary for two qubit basis gates
        """
        no_noise_channels = [np.eye(4, dtype=np.complex128), np.zeros((4,4), dtype=np.complex128)]
        for qubit_coupler in self.basis_gates[1]:
            gate_errors = two_qubit_gate_error_instructions.setdefault(qubit_coupler, {})
            missing = [
                (q0, q1) for q0, neighbours in connectivity_map.items() for q1 in neighbours if q0 < q1 and (q0, q1) not in gate_errors and (q1, q0) not in gate_errors
            ]
            if missing:
                self.logger.warning("No {} gate errors found for qubit pairs {} and are treated as noise less gates".format(qubit_coupler, missing))
            for q0, q1 in missing:
                gate_errors[(q0, q1)] = {"qubit_channel" : no_noise_channels}
                gate_errors[(q1, q0)] = {"qubit_channel" : no_noise_channels}
        return two_qubit_gate_error_instructions

    def _extract_measurement_errors(self,
                                    data:list,
                                    extract_qubits:list[int]
                                )->dict:
        """
        Extracts the measurement (readout) errors from the noise model data. Requested qubits without readout data are left out of the result; a warning is logged if no readout data is found for any requested qubit or if a requested qubit index exceeds the largest qubit index with readout data.

        Parameters
        ----------
        data : list
            List of Noise model entries from Qiskit JSON.
        extract_qubits : list[int]
            List of qubits for which to extract measurement errors.

        Returns
        -------
        dict
            Dictionary {qubit: np.ndarray} with the 2x2 readout matrix of each qubit, the transpose of the Qiskit roerror probabilities: entry [j, i] is the probability of measuring j when the qubit is in state i.

        Raises
        ------
        ValueError
            If more qubits are requested than the noise model has readout errors for.
        """
        measurement_errors = {}
        system_qubits = []
        for entry in data:
            if entry.get("type") != "roerror":
                continue
            operations = entry.get("operations", [])
            target_ops = ["measure"]
            if target_ops and not any(op in target_ops for op in operations):
                continue
            gate_qubits_list = entry.get("gate_qubits", [])
            system_qubits.append(gate_qubits_list[0][0])
            if gate_qubits_list[0][0] in extract_qubits:
                prob_matrix = entry.get("probabilities", [])
                measurement_errors[gate_qubits_list[0][0]] = np.array(prob_matrix).T
        if len(extract_qubits) > len(system_qubits):
            raise ValueError("Requested measurement errors for qubits that exceed the number of qubits in the system.")
        if not measurement_errors:
            self.logger.warning("No measurement errors found for the specified qubits.")
        if max(extract_qubits) > max(system_qubits):
            self.logger.warning("Requested measurement errors for qubits that that are not in the system.")
        return measurement_errors

    def build_qubit_gate_model(self)->tuple[dict, dict, dict, dict]:
        """
        Builds the qubit gate model by extracting the single-qubit gate, two-qubit gate and measurement errors of the qubits in use from the noise model and converting them into Kraus channels and readout matrices.

        If a qubit layout other than [0, ..., num_qubits-1] is used, all qubit keys of the outputs (and self.qubit_coupling_map) are relabelled from physical qubits to logical indices 0..num_qubits-1, where logical qubit i is physical qubit qubit_layout[i]. Otherwise the keys are the physical qubits 0..num_qubits-1.

        Returns
        -------
        tuple[dict, dict, dict, dict]
            A tuple (single_qubit_errors, two_qubit_errors, measurement_errors, connectivity_map):

            - single_qubit_errors : {qubit: {gate: {"qubit_channel": list[np.ndarray]}}} with the 2x2 Kraus operators of every single qubit basis gate.
            - two_qubit_errors : {gate: {(q0, q1): {"qubit_channel": list[np.ndarray]}}} with the 4x4 Kraus operators of every two qubit basis gate, q0 being the most significant qubit. The pairs are the directed pairs of the noise model; connected pairs without error data for a gate get a noiseless channel in both directions.
            - measurement_errors : {qubit: np.ndarray} with the 2x2 readout matrix, entry [j, i] being the probability of measuring j when the qubit is in state i.
            - connectivity_map : {qubit: [neighbouring qubits]}, symmetric.

        Raises
        ------
        ValueError
            - If the noise model does not contain data for some of the requested qubits because they do not exist on the physical device.
            - If the noise model does not contain information regarding the specified basis gates.
            - If more qubits are requested than the noise model has readout errors for.
            - If the processed Kraus operators of a gate do not form a CPTP map, or a two qubit gate error contains an unsupported instruction.
            - If the qubits in use are not connected on the device (the connectivity map has more than one connected component).
        UserWarning
            Raised as an exception (not issued as a warning):

            - If no two qubit gate errors are found for the basis gates and more than one qubit is used.
            - If no single qubit gate errors are found while two qubit gate errors are present.
        AssertionError
            If the threshold filters out all single qubit error terms of a gate.
        """
        device_qubits = {
            q for entry in self.noise_model["errors"] for gate_qubits in entry.get("gate_qubits", []) for q in gate_qubits
        }
        unknown_qubits = [
            q for q in self.use_qubits if q not in device_qubits
        ]
        if unknown_qubits:
            raise ValueError("Noise model has no data for qubits {} and the qubits may not exist on the device".format(unknown_qubits))
        single_qubit_errors = self._extract_single_qubit_qerrors(
            self.noise_model["errors"],
            self.basis_gates[0],
            self.use_qubits
        )

        two_qubit_errors = self._extract_two_qubit_errors(
            self.noise_model["errors"],
            self.use_qubits,
            self.basis_gates[1]
        )
        self._initialize_noise_maps()

        if single_qubit_errors == {} and all(two_qubit_errors[gate] == {} for gate in self.basis_gates[1]):
            raise ValueError("Provided noise model does not contain information regarding the specified basis gates.")
        if all(two_qubit_errors[gate] == {} for gate in self.basis_gates[1]) and len(self.use_qubits) > 1:
            raise UserWarning("No information on two qubit gate errors were found.")
        if single_qubit_errors == {} and not all(two_qubit_errors[gate]=={} for gate in self.basis_gates[1]):
            raise UserWarning("No information on single qubit gate errors were found.")
        
        measurement_errors = self._extract_measurement_errors(self.noise_model["errors"],
                                                              self.use_qubits)

        self.logger.info("Completed Extraction of Measurement Errors.")
        self.logger.info("Completed Extraction of two-qubit gate Errors.\nStarting post-processing on Single Qubit Errors.")
        single_qubit_error_instructions = self._post_process_single_qubit_errors(single_qubit_errors, self.basis_gates[0])
        self.logger.info("Completed post-processing on Single Qubit Errors.")

        two_qubit_error_post_processed = self._post_process_two_qubit_errors(two_qubit_errors, self.threshold)
        self.logger.info("Building Noise Operators for Two Qubit Gate Errors.")

        two_qubit_gate_error_instructions = self._get_two_qubit_gate_noise_operators(two_qubit_error_post_processed)

        self.logger.info("Completed building Noise Operators for Two Qubit Gate Errors.\nExtracting Measurement Errors.")
        self.logger.info("Preparing Qubit Connectivity Map for Requested Qubits")
        connectivity_map = self._create_connectivity_map(two_qubit_gate_error_instructions, self.use_qubits)
        components = connected_components(connectivity_map)
        if len(components) > 1:
            raise ValueError(
                "Qubits {} are not connected on device".format((list(self.use_qubits), components))
            )
        two_qubit_gate_error_instructions = self._fill_missing_coupler_error(
            two_qubit_gate_error_instructions,
            connectivity_map
        )
        self.logger.info("Qubit Connectivity Map Prepared.")
        self.logger.info("Returning Single Qubit Error Instructions, Two Qubit Gate Error Instructions, Measurement Errors and Connectivity Map.")
        if self.use_qubits != list(range(self.num_qubits)):
            (single_qubit_error_instructions, two_qubit_gate_error_instructions, measurement_errors, connectivity_map, self.qubit_coupling_map) = select_and_relabel(
                single_qubit_error_instructions,
                two_qubit_gate_error_instructions,
                measurement_errors,
                connectivity_map,
                self.qubit_coupling_map,
                self.use_qubits
            )
        return single_qubit_error_instructions, two_qubit_gate_error_instructions, measurement_errors, connectivity_map