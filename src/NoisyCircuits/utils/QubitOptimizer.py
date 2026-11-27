r"""
This module selects the physical qubits (the qubit layout) on which a circuit is simulated, using the calibration data in the noise model of an IBM device.

Every physical qubit and every coupler gets a log-fidelity weight computed from the noise model:

- The average gate infidelity :math:`e` of each error channel is obtained from its process fidelity :math:`F_{pro}` as :math:`e = 1 - (d F_{pro} + 1) / (d + 1)` (:math:`d = 2` for single qubit and :math:`d = 4` for two qubit gates). The readout error is the mean of the two off-diagonal entries of the assignment matrix.
- The weight of a qubit is the mean of :math:`\ln(1 - e)` over its single qubit basis gates plus :math:`\ln(1 - e_{readout})`.
- The weight of a coupler is the mean of :math:`\ln(1 - e)` over the two qubit basis gates and both directions of the coupler.

The class QubitLayoutOptimizer chooses the layout that maximises the summed log-fidelity of the qubits and couplers it uses, for the qubit interaction pattern given by one of the entries of INTERACTIONS:

- "nearest_neighbour": the logical qubits form a chain, i.e. logical qubits i and i + 1 are placed on directly coupled physical qubits. The score of a chain is the sum of the weights of its qubits and of the couplers between consecutive qubits. If no chain of the requested length is found, a cluster solution as for "all_to_all" is returned instead.
- "all_to_all": the qubits form a compact connected cluster. Clusters are ranked first by the number of extra hops, i.e. the sum over all qubit pairs of (shortest path length inside the cluster - 1), then by the summed weights of the chosen qubits and of all couplers inside the cluster.

Qubits and couplers with high errors can be excluded before the search with an error cutoff, given either as one value for all keys or as a dictionary with the keys:

- "single": excludes qubits whose worst single qubit basis gate infidelity exceeds the cutoff.
- "double": excludes couplers for which the infidelity of any two qubit basis gate (in either direction) exceeds the cutoff.
- "readout": excludes qubits whose readout error exceeds the cutoff.

The module also provides helpers that restrict and relabel the noise data to a chosen layout (select_and_relabel), find the connected components of a connectivity map (connected_components) and remove couplers from a connectivity map (remove_couplers). An example usage is as follows:

Example:
    >>> from NoisyCircuits.utils.QubitOptimizer import QubitLayoutOptimizer
    >>> optimizer = QubitLayoutOptimizer(noise_model=noise_model, basis_gates=[["sx", "x"], ["cz"]], interaction="all_to_all", error_cutoff={"double": 0.05})
    >>> layout = optimizer.best_layout(n=5, time_limit=30.0, n_jobs=2)

Additionally, it needs to be noted that QuantumCircuit runs the optimizer automatically when its qubit_layout is given as one of the entries of INTERACTIONS.
"""

import math
import os
import time
import warnings
import numpy as np
from collections import deque
from joblib import Parallel, delayed


__all__ = [
    "INTERACTIONS",
    "QubitLayoutOptimizer",
    "remove_couplers",
    "select_and_relabel",
    "connected_components"
]

INTERACTIONS = [
    "nearest_neighbour",
    "all_to_all"
]

_CUTOFF_KEYS = (
    "single",
    "double",
    "readout"
)

_LOCAL_OPERATORS = {
    "id" : (np.eye(2, dtype=np.complex128), ),
    "i" : (np.eye(2, dtype=np.complex128),),
    "x" : (np.array([[0, 1], [1, 0]], dtype=np.complex128), ),
    "y" : (np.array([[0, -1j], [1j, 0]], dtype=np.complex128), ),
    "z" : (np.array([[1, 0], [0, -1]], dtype=np.complex128), ), 
    "reset" : (
                np.array([[1, 0], [0, 0]], dtype=np.complex128),
                np.array([[0, 1], [0, 0]], dtype=np.complex128)
            )
}

_LOG_FIDELITY_FLOOR = np.log(1e-12)


def log_fidelity(error : float) -> float:
    r"""
    Computes the log-fidelity :math:`\ln(1 - e)` of an error rate.

    Parameters
    ----------
    error : float
        The error rate (infidelity) :math:`e`.

    Returns
    -------
    float
        :math:`\ln(1 - e)`, or :math:`\ln(10^{-12})` when :math:`e \geq 1 - 10^{-12}`.
    """
    return math.log1p(-error) if error < 1 - 1e-12 else _LOG_FIDELITY_FLOOR

def _average_log_infidelity(
        process_fidelity : float,
        d : int
    ) -> float:
    r"""
    Converts a process fidelity into the average gate infidelity. No logarithm is taken despite the name.

    Parameters
    ----------
    process_fidelity : float
        The process fidelity :math:`F_{pro}` of the error channel with the identity channel.
    d : int
        The dimension of the Hilbert space (2 for single qubit and 4 for two qubit channels).

    Returns
    -------
    float
        The average gate infidelity :math:`\max(0, 1 - (d F_{pro} + 1) / (d + 1))`.
    """
    return max(0.0, 1.0 - (d * process_fidelity  + 1.0) / (d + 1.0))

def channel_infidelity(kraus_ops : list[np.ndarray]) -> float:
    r"""
    Computes the average gate infidelity of a channel given by its Kraus operators. This function is not used inside NoisyCircuits.

    Parameters
    ----------
    kraus_ops : list[np.ndarray]
        The Kraus operators :math:`K_i` of the channel, all of shape (d, d).

    Returns
    -------
    float
        The average gate infidelity :math:`\max(0, 1 - (\sum_i |\mathrm{Tr}(K_i)|^2 + d) / (d (d + 1)))`.
    """
    d =kraus_ops[0].shape[0]
    overlap = np.sum(np.abs(np.trace(k)) ** 2 for k in kraus_ops)
    return max(0.0, 1.0 - (overlap + d) / (d * (d + 1.0)))

def readout_infidelity(confusion_matrix : np.ndarray) -> float:
    """
    Computes the readout error of a qubit as the mean of its two assignment errors.

    Parameters
    ----------
    confusion_matrix : np.ndarray
        The 2x2 assignment probability matrix (any array-like), entry [i, j] being the probability of measuring j when the qubit is in state i. This is the "probabilities" field of a "roerror" entry of the noise model.

    Returns
    -------
    float
        0.5 * (confusion_matrix[0, 1] + confusion_matrix[1, 0]).
    """
    confusion_matrix =np.asarray(confusion_matrix, dtype=np.float64)
    return 0.5 * (confusion_matrix[0, 1] + confusion_matrix[1, 0])

def select_and_relabel(
        single_qubit_errors : dict,
        two_qubit_errors : dict,
        measurement_errors : dict,
        connectivity : dict,
        coupling_map : list[tuple[int, int]],
        layout : list[int]
    ) -> tuple[dict, dict, dict, dict, list[tuple[int, int]]]:
    """
    Restricts the noise data and the connectivity to the physical qubits of a layout and relabels them as logical qubits.

    Physical qubit layout[i] becomes logical qubit i. Entries that involve qubits outside the layout are dropped.

    Parameters
    ----------
    single_qubit_errors : dict
        Single qubit error data keyed by physical qubit.
    two_qubit_errors : dict
        Two qubit error data, mapping each gate name to a dictionary keyed by physical qubit pairs (a, b).
    measurement_errors : dict
        Measurement error data keyed by physical qubit.
    connectivity : dict
        Mapping of each physical qubit to the list of its coupled physical qubits.
    coupling_map : list[tuple[int, int]]
        List of coupled physical qubit pairs.
    layout : list[int]
        The physical qubits to keep, in logical qubit order.

    Returns
    -------
    tuple[dict, dict, dict, dict, list[tuple[int, int]]]
        The single qubit errors, two qubit errors, measurement errors, connectivity map and coupling map in logical qubit labels. Layout qubits missing from an input dictionary are also missing from the corresponding output.

    Raises
    ------
    ValueError
        - If the layout contains duplicate physical qubits.
    """
    if len(set(layout)) != len(layout):
        raise ValueError("Layout contains duplicate physical qubits.")
    p2l = {
        p : i for i, p in enumerate(layout)
    }
    single = {
        i : single_qubit_errors[p] for i, p in enumerate(layout) if p in single_qubit_errors
    }
    double = {
        gate : {(p2l[a], p2l[b]) : v for (a,b), v in pairs.items() if a in p2l and b in p2l} for gate, pairs in two_qubit_errors.items()
    }
    measurement = {
        i : measurement_errors[p] for i,p in enumerate(layout) if p in measurement_errors
    }
    conn = {
        i : [p2l[x] for x in connectivity[p] if x in p2l] for i,p in enumerate(layout) if p in connectivity
    }
    coupling = [
        (p2l[a], p2l[b]) for a,b in coupling_map if a in p2l and b in p2l
    ]
    return single, double, measurement, conn, coupling

def connected_components(
        connectivity : dict
    ) -> list[list[int]]:
    """
    Finds the connected components of a connectivity map with a depth-first search.

    Parameters
    ----------
    connectivity : dict
        Mapping of each qubit to an iterable of its neighbours. Every neighbour must also be a key.

    Returns
    -------
    list[list[int]]
        The connected components, each as a sorted list of qubits, ordered by the first key of each component in connectivity.
    """
    seen, components = set(), []
    for start in connectivity:
        if start in seen:
            continue
        seen.add(start)
        component, stack = [start], [start]
        while stack:
            for v in connectivity[stack.pop()]:
                if v not in seen:
                    seen.add(v)
                    component.append(v)
                    stack.append(v)
        components.append(sorted(component))
    return components

def remove_couplers(
        connectivity : dict,
        coupling_map : list[tuple[int, int]],
        couplers : list[tuple[int, int]]
    ) -> tuple[dict, list[tuple[int, int]]]:
    """
    Removes couplers from a connectivity map and a coupling map. Both directions of every coupler are removed.

    Parameters
    ----------
    connectivity : dict
        Mapping of each qubit to the list of its neighbours.
    coupling_map : list[tuple[int, int]]
        List of coupled qubit pairs.
    couplers : list[tuple[int, int]]
        The couplers to remove; the order of the two qubits does not matter.

    Returns
    -------
    tuple[dict, list[tuple[int, int]]]
        The new connectivity map and coupling map without the removed couplers. The inputs are not modified.
    """
    removed ={frozenset(c) for c in couplers}
    conn = {
        q : [x for x in nnbs if frozenset((q, x)) not in removed] for q, nnbs in connectivity.items()
    }
    coupling = [
        c for c in coupling_map if frozenset(c) not in removed
    ]
    return conn, coupling

class _ProcessFidelityCalculator:
    """
    Computes process fidelities of noise model error channels with the identity channel.

    Error terms are treated as products of single qubit channels. The process fidelity of every composed single qubit channel is cached, so repeated error terms are evaluated only once.

    Attributes
    ----------
    cache : dict
        Maps the key of a sequence of steps (see chain) to its process fidelity.
    """
    def __init__(self) -> None:
        """
        Initializes the calculator with an empty cache.
        """
        self.cache = {}

    @staticmethod
    def operators(
        name : str,
        params : list[np.ndarray]
    ) -> tuple:
        """
        Returns the single qubit operators of a noise instruction.

        Parameters
        ----------
        name : str
            The instruction name: "kraus" or one of "id", "i", "x", "y", "z" and "reset" (lower case).
        params : list
            For "kraus", the Kraus matrices as nested lists of [real, imaginary] pairs. Ignored otherwise.

        Returns
        -------
        tuple[np.ndarray, ...]
            The Kraus operators of the instruction: one unitary for "id", "i", "x", "y" and "z", and |0><0| and |0><1| for "reset".

        Raises
        ------
        ValueError
            - If the instruction name is not supported.
        """
        if name == "kraus":
            return tuple(np.array([[complex(*e) for e in row] for row in matrix], dtype=np.complex128) for matrix in params)
        if name not in _LOCAL_OPERATORS:
            raise ValueError("Unsuported Noise Instruction : {}".format(name))
        return _LOCAL_OPERATORS[name]

    def chain(
            self,
            steps : tuple
    ) -> float:
        r"""
        Computes the process fidelity of a sequence of single qubit operations with the identity channel.

        The Kraus operators of the steps are composed in order (the first step acts first) and the process fidelity :math:`\sum_i |\mathrm{Tr}(K_i)|^2 / 4` of the composed channel is returned. Results are cached by the (name, key) pairs of the steps.

        Parameters
        ----------
        steps : tuple
            Sequence of (name, key, params) triples as returned by step.

        Returns
        -------
        float
            The process fidelity of the composed channel.

        Raises
        ------
        ValueError
            - If a step name is not supported (see operators).
        """
        key = tuple(step[:2] for step in steps)
        if key not in self.cache:
            kraus = [np.eye(2, dtype=np.complex128)]
            for name, _, params in steps:
                kraus = [op @ k for op in self.operators(name, params) for k in kraus]
            self.cache[key] = sum(abs(np.trace(k)) ** 2 for k in kraus) / 4.0
        return self.cache[key]

    @staticmethod
    def step(
        name : str,
        params : list[np.ndarray]
    ) -> tuple:
        """
        Converts a noise instruction into a hashable step for chain.

        Parameters
        ----------
        name : str
            The instruction name.
        params : list
            The instruction parameters (only used for "kraus").

        Returns
        -------
        tuple
            ("kraus", id(params), params) for Kraus instructions, otherwise (name.lower(), None, None). Kraus steps are therefore cached by the identity of their params object.
        """
        if name == "kraus":
            return (name, id(params), params)
        return (name.lower(), None, None)

    def single_qubit_term(
            self,
            term : list[dict]
    ) -> float:
        """
        Computes the process fidelity of one error term of a single qubit error.

        Parameters
        ----------
        term : list[dict]
            The noise instructions of the term, each with a "name" and optionally "params". They are applied in order.

        Returns
        -------
        float
            The process fidelity of the term.

        Raises
        ------
        ValueError
            - If an instruction name is not supported (see operators).
        """
        return self.chain(tuple(self.step(g["name"], g.get("params")) for g in term))

    def two_qubit_term(
            self,
            term : list[dict]
    ) -> float:
        """
        Computes the process fidelity of one error term of a two qubit error as the product of two single qubit process fidelities.

        A "pauli" instruction contributes one Pauli operator per qubit: character i of its label (default "II") acts on qubits[i]. A single qubit instruction is applied after the Pauli operator of its qubit; one such instruction per qubit is supported (a later one replaces an earlier one).

        Parameters
        ----------
        term : list[dict]
            The noise instructions of the term, each with a "name", "qubits" (positions 0 and 1 within the gate) and optionally "params".

        Returns
        -------
        float
            The product of the process fidelities of the channels on qubit 0 and qubit 1.

        Raises
        ------
        ValueError
            - If the term contains a multi-qubit instruction other than "pauli".
            - If an instruction name is not supported (see operators).
        """
        pauli, local = {}, {}
        for g in term:
            if g["name"] == "pauli":
                label = (g.get("params") or ["II"])[0]
                for i, q in enumerate(g["qubits"]):
                    if i < len(label):
                        pauli[q] = label[i]
            elif len(g["qubits"]) == 1:
                local[g["qubits"][0]] = self.step(g["name"], g.get("params"))
            else:
                raise ValueError("Unsupported two-qubit noise instruction : {}".format(g["name"]))
        value = 1.0
        for q in (0, 1):
            steps = []
            if q in pauli:
                steps.append(self.step(pauli[q], None))
            steps.append(local.get(q, ("id", None, None)))
            value *= self.chain(tuple(steps))
        return value

    def entry(
            self,
            entry : dict
    ) -> float:
        """
        Computes the process fidelity of a quantum error entry of the noise model.

        Parameters
        ----------
        entry : dict
            A "qerror" entry of the noise model with "gate_qubits", "probabilities" and "instructions". It is treated as a single qubit error if its first gate_qubits entry has one qubit and as a two qubit error otherwise.

        Returns
        -------
        float
            The probability-weighted mean of the process fidelities of the error terms, normalised by the total probability.

        Raises
        ------
        ValueError
            - If the probabilities of the entry do not sum to a positive value.
            - If an instruction of the entry is not supported (see single_qubit_term and two_qubit_term).
        """
        n_qubits = len(entry["gate_qubits"][0])
        term_value = self.single_qubit_term if n_qubits == 1 else self.two_qubit_term
        total = float(sum(entry["probabilities"]))
        if total <= 0:
            raise ValueError("Error entry {} on {} has no probability mass".format(entry.get("operations"), entry["gate_qubits"]))
        return sum(p * term_value(instruction) for p, instruction in zip(entry["probabilities"], entry["instructions"])) / total


class QubitLayoutOptimizer:
    """
    Chooses the physical qubits for a circuit from the noise model by maximising the summed log-fidelity of the qubits and couplers used.

    On construction, the noise model is converted into qubit weights (node_weight) and coupler weights (edge_weight), the error cutoff is applied and the device graph (adjacency) is built from the remaining qubits and couplers. The layout itself is computed by best_layout.

    Parameters
    ----------
    noise_model : dict
        The noise model to use. Provided as a JSON-ised dictionary with a list of "errors" entries ("qerror" and "roerror").
    basis_gates : list[list[str]]
        List of basis gates for single qubit and two qubit operators. Only the errors of these gates are used.
    interaction : str, optional
        The qubit interaction pattern, one of INTERACTIONS ("nearest_neighbour" or "all_to_all"). Defaults to "nearest_neighbour".
    error_cutoff : float | dict | None, optional
        Maximum error of the qubits and couplers that are considered. A number applies to all keys; a dictionary may contain the keys "single", "double" and "readout" (None values are ignored). Values must be between 0 and 1. Defaults to None (nothing is excluded).

    Attributes
    ----------
    interaction : str
        The qubit interaction pattern.
    error_cutoff : dict
        The parsed error cutoff, mapping "single", "double" and/or "readout" to a float.
    single_qubit_infidelity : dict[int, dict[str, float]]
        Average gate infidelity of each single qubit basis gate on each physical qubit.
    two_qubit_infidelity : dict[str, dict[tuple[int, int], float]]
        Average gate infidelity of each two qubit basis gate on each directed physical qubit pair.
    readout_error : dict[int, float]
        Readout error of each physical qubit.
    node_weight : dict[int, float]
        Log-fidelity weight of each available physical qubit (excluded qubits removed).
    edge_weight : dict[frozenset, float]
        Log-fidelity weight of each coupler (excluded couplers removed).
    excluded_qubits : list[int]
        Sorted physical qubits excluded by the error cutoff.
    excluded_couplers : list[tuple[int, int]]
        Sorted couplers, each as a sorted physical qubit pair, excluded by the error cutoff.
    adjacency : dict[int, set[int]]
        Neighbours of each available qubit over the available couplers.
    is_optimal : bool | None
        None until best_layout is called. Afterwards True if the last search completed and proved the returned layout optimal, and False if it stopped at the time limit or a chain search fell back to a cluster solution.

    Raises
    ------
    TypeError
        - If interaction is not a string.
        - If error_cutoff is not None, a number or a dictionary.
    ValueError
        - If interaction is not one of INTERACTIONS.
        - If error_cutoff contains unknown keys or values outside [0, 1].
        - If an error entry of the noise model has no probability mass or contains an unsupported noise instruction.

    Notes
    -----
    Warnings are issued when qubits have readout data but no single qubit gate data (they get the single qubit weight of the worst qubit) and when qubits or couplers are excluded by the error cutoff.
    """
    def __init__(
            self,
            noise_model : dict,
            basis_gates : list[list[str]],
            interaction : str = "nearest_neighbour",
            error_cutoff : float | dict | None = None
    ) -> None:
        """
        Initializes the optimizer with the noise model, the basis gates, the interaction pattern and the error cutoff.
        """
        if not isinstance(interaction, str):
            raise TypeError("interaction must be of type string")
        if interaction not in INTERACTIONS:
            raise ValueError("interaction must be one of {}".format(INTERACTIONS))
        self.interaction = interaction
        self.error_cutoff = self._parse_error_cutoff(error_cutoff)
        self._read_noise_model(noise_model, basis_gates)
        self.node_weight = self._node_weights()
        self.edge_weight = self._edge_weights()
        self.excluded_qubits, self.excluded_couplers = self._apply_error_cutoff()
        self.adjacency = {
            q : set() for q in self.node_weight
        }
        for edge in self.edge_weight:
            a, b = tuple(edge)
            if a in self.adjacency and b in self.adjacency:
                self.adjacency[a].add(b)
                self.adjacency[b].add(a)
        self.is_optimal = None

    def _read_noise_model(
            self,
            noise_model : dict,
            basis_gates : list[list[str]]
    ) -> None:
        """
        Reads the single qubit, two qubit and readout errors of the basis gates from the noise model.

        Sets single_qubit_infidelity, two_qubit_infidelity and readout_error. A single qubit "qerror" entry is assigned to every single qubit basis gate among its operations; a two qubit entry is assigned to its first operation if that is a two qubit basis gate. Other entries are ignored.

        Parameters
        ----------
        noise_model : dict
            The noise model as a JSON-ised dictionary.
        basis_gates : list[list[str]]
            List of basis gates for single qubit and two qubit operators.

        Raises
        ------
        ValueError
            - If an error entry has no probability mass or contains an unsupported noise instruction.
        """
        single_gates, double_gates =set(basis_gates[0]), set(basis_gates[1])
        calculator = _ProcessFidelityCalculator()
        self.single_qubit_infidelity, self.readout_error = {}, {}
        self.two_qubit_infidelity = {
            g : {} for g in basis_gates[1]
        }
        for entry in noise_model["errors"]:
            operations = entry.get("operations", [])
            gate_qubits = entry.get("gate_qubits", [])
            if entry.get("type") == "roerror":
                for qubits in gate_qubits:
                    self.readout_error[qubits[0]] = readout_infidelity(entry["probabilities"])
                continue
            if entry.get("type") != "qerror" or not gate_qubits:
                continue
            if len(gate_qubits[0]) == 1:
                targets = [
                    op for op in operations if op in single_gates
                ]
                if not targets:
                    continue
                error = _average_log_infidelity(calculator.entry(entry), 2)
                for qubits in gate_qubits:
                    for op in targets:
                        self.single_qubit_infidelity.setdefault(qubits[0], {})[op] = error
            elif len(gate_qubits[0]) == 2 and operations and operations[0] in double_gates:
                error = _average_log_infidelity(calculator.entry(entry), 4)
                for qubits in gate_qubits:
                    self.two_qubit_infidelity[operations[0]][tuple(qubits)] = error

    def _node_weights(self) -> dict:
        """
        Computes the log-fidelity weight of every qubit with single qubit gate or readout data.

        The weight is the mean of log_fidelity over the single qubit basis gate infidelities plus the log_fidelity of the readout error (0 if there is none). Qubits without single qubit gate data get the lowest single qubit term of all qubits (0.0 if no qubit has such data) and a warning is issued.

        Returns
        -------
        dict[int, float]
            Mapping of physical qubit to its weight.
        """
        log_f1 = {
            q : float(np.mean([log_fidelity(e) for e in per_gate.values()])) for q, per_gate in self.single_qubit_infidelity.items() if per_gate
        }
        qubits = set(self.single_qubit_infidelity) | set(self.readout_error)
        worst = min(log_f1.values()) if log_f1 else 0.0
        missing = sorted(qubits - set(log_f1))
        if missing:
            warnings.warn("No single qubit noise data for qubits {} found. Setting them to worst qubits".format(missing))
        return {
            q : log_f1.get(q, worst) + log_fidelity(self.readout_error.get(q, 0.0)) for q in qubits
        }

    def _edge_weights(self) -> dict:
        """
        Computes the log-fidelity weight of every coupler with two qubit gate data.

        For each basis gate, log_fidelity is averaged over the available directions of the coupler; the weight is the mean of these values over the gates.

        Returns
        -------
        dict[frozenset, float]
            Mapping of coupler (frozenset of two physical qubits) to its weight.
        """
        per_edge = {}
        for g, pairs in self.two_qubit_infidelity.items():
            for (q1, q2), error in pairs.items():
                per_edge.setdefault(frozenset((q1, q2)), {}).setdefault(g, []).append(log_fidelity(error))
        return {
            e : float(np.mean([np.mean(v) for v in per_gate.values()])) for e, per_gate in per_edge.items()
        }

    @staticmethod
    def _parse_error_cutoff(error_cutoff : float | dict | None) -> dict:
        """
        Validates the error cutoff and converts it into a dictionary.

        Parameters
        ----------
        error_cutoff : float | dict | None
            None, a number (applied to "single", "double" and "readout") or a dictionary with a subset of these keys. None values in the dictionary are dropped.

        Returns
        -------
        dict
            Mapping of cutoff key to float; empty if error_cutoff is None.

        Raises
        ------
        TypeError
            - If error_cutoff is not None, a number (bool is rejected) or a dictionary.
        ValueError
            - If the dictionary contains keys other than "single", "double" and "readout".
            - If a cutoff value is not between 0 and 1.
        """
        if error_cutoff is None:
            return {}
        if isinstance(error_cutoff, (int, float)) and not isinstance(error_cutoff, bool):
            cutoff = {
                key : float(error_cutoff) for key in _CUTOFF_KEYS
            }
        elif isinstance(error_cutoff, dict):
            unknown_keys = set(error_cutoff) - set(_CUTOFF_KEYS)
            if unknown_keys:
                raise ValueError("Unknown keys found in error cutoff {}\nUse {} instead".format(sorted(unknown_keys), _CUTOFF_KEYS))
            cutoff = {
                key : float(value) for key, value in error_cutoff.items() if value is not None
            }
        else:
            raise TypeError("Unknown type for error_cutoff")
        if any(not 0.0 <= value <= 1.0 for value in cutoff.values()):
            raise ValueError("Cutoff values must be between 0 and 1")
        return cutoff

    def _apply_error_cutoff(self) -> tuple[list[int], list[tuple[int, int]]]:
        """
        Removes the qubits and couplers whose errors exceed the cutoff from node_weight and edge_weight.

        A qubit is excluded if its worst single qubit basis gate infidelity exceeds the "single" cutoff or its readout error exceeds the "readout" cutoff. A coupler is excluded if the infidelity of any two qubit basis gate in either direction exceeds the "double" cutoff. A warning lists the excluded qubits and couplers.

        Returns
        -------
        tuple[list[int], list[tuple[int, int]]]
            The sorted excluded qubits and the sorted excluded couplers, each as a sorted qubit pair.
        """
        cutoff = self.error_cutoff
        excluded_qubits = set()
        if "single" in cutoff:
            excluded_qubits |= {
                q for q, per_gate in self.single_qubit_infidelity.items() if per_gate and max(per_gate.values()) > cutoff["single"]
            }
        if "readout" in cutoff:
            excluded_qubits |= {
                q for q, error in self.readout_error.items() if error > cutoff["readout"]
            }
        excluded_couplers = set()
        if "double" in cutoff:
            for pairs in self.two_qubit_infidelity.values():
                excluded_couplers |= {
                    frozenset(pair) for pair, error in pairs.items() if error > cutoff["double"]
                }
        for qubit in excluded_qubits:
            self.node_weight.pop(qubit, None)
        for coupler in excluded_couplers:
            self.edge_weight.pop(coupler, None)
        if excluded_qubits or excluded_couplers:
            warnings.warn("Following Qubits and couplers excluded due to high errors.\nExcluded Qubits : {}\nExcluded Couplers : {}".format(excluded_qubits, excluded_couplers))
        return sorted(excluded_qubits), sorted(tuple(sorted(e)) for e in excluded_couplers)

    def _induced_distances(
            self, 
            qubits : list[int]
    ) -> dict:
        """
        Computes the shortest path lengths between the given qubits inside the subgraph they induce.

        Parameters
        ----------
        qubits : list[int]
            The qubits of the subgraph.

        Returns
        -------
        dict[int, dict[int, int]]
            For each source qubit, the number of hops to every qubit reachable within the subgraph (unreachable qubits are absent).
        """
        members = set(qubits)
        dist = {}
        for source in qubits:
            seen = {source : 0}
            queue = deque([source])
            while queue:
                u = queue.popleft()
                for v in self.adjacency[u]:
                    if v in members and v not in seen:
                        seen[v] = seen[u] + 1
                        queue.append(v)
            dist[source] = seen
        return dist

    def layout_cost(
        self,
        layout : list[int],
        interaction : str | None = None
    ) -> tuple[int, float]:
        """
        Computes the cost of a layout.

        For "nearest_neighbour", hops is the sum over consecutive qubits of (shortest path length - 1) and the fidelity contains the couplers between directly coupled consecutive qubits. For "all_to_all", hops is the sum over all qubit pairs and the fidelity contains every coupler inside the layout. Path lengths are measured inside the subgraph induced by the layout. In both cases the fidelity also contains the weights of all layout qubits.

        Parameters
        ----------
        layout : list[int]
            The physical qubits, in logical qubit order.
        interaction : str | None, optional
            The interaction pattern to evaluate, one of INTERACTIONS. Defaults to None (uses the interaction attribute).

        Returns
        -------
        tuple[int, float]
            The number of extra hops (lower is better) and the summed log-fidelity (higher is better).

        Raises
        ------
        ValueError
            - If interaction is not one of INTERACTIONS.
            - If a qubit is unavailable (excluded by the error cutoff or without noise data).
            - If the layout qubits are not connected.
        """
        if interaction is None:
            interaction = self.interaction
        if interaction not in INTERACTIONS:
            raise ValueError(f"interaction must be in {INTERACTIONS}")
        unavailable = sorted(set(layout) - set(self.adjacency))
        if unavailable:
            raise ValueError("Qubits {} are unavailable due to exclusion by high error rates or no data".format(unavailable))
        dist = self._induced_distances(layout)
        if len(dist[layout[0]]) != len(layout):
            raise ValueError("Selected qubits are not connected.")
        fidelity = sum(self.node_weight[q] for q in layout)
        members = set(layout)
        if interaction == INTERACTIONS[0]:
            hops = sum(dist[a][b] - 1 for a, b in zip(layout, layout[1:]))
            fidelity += sum(self.edge_weight[frozenset((a, b))] for a, b in zip(layout, layout[1:]) if frozenset((a, b)) in self.edge_weight)
        else:
            hops = sum(dist[a][b] - 1 for i, a in enumerate(layout) for b in layout[i + 1:])
            fidelity += sum(w for e, w in self.edge_weight.items() if e <= members)
        return hops, fidelity

    def best_layout(
            self,
            n : int,
            time_limit : float | None = 60.0,
            n_jobs : int = 1
    ) -> list[int]:
        """
        Finds the best layout of n physical qubits for the interaction pattern and sets is_optimal.

        For "nearest_neighbour", the qubit chain with the highest summed log-fidelity is searched with a branch and bound search over simple paths. If no chain is found, a warning is issued and the best "all_to_all" cluster is returned with is_optimal set to False. For "all_to_all", the most compact connected cluster (fewest extra hops, then highest summed log-fidelity, see layout_cost) is searched with a heuristic followed by an exhaustive branch and bound search. For n = 1, the qubit with the highest weight is returned.

        Parameters
        ----------
        n : int
            The number of qubits.
        time_limit : float | None, optional
            Time limit in seconds for each search phase (the chain search and the exhaustive cluster search), so a chain search that falls back to a cluster search can take up to twice this time. None uses 60 seconds per search phase. Defaults to 60.0.
        n_jobs : int, optional
            Number of parallel joblib workers for the exhaustive cluster search; -1 uses all CPU cores available to the process. Defaults to 1.

        Returns
        -------
        list[int]
            The physical qubits; entry i is the physical qubit of logical qubit i. A cluster is ordered by a depth-first traversal starting from a qubit with the fewest neighbours inside the cluster.

        Raises
        ------
        TypeError
            - If n or n_jobs is not an integer.
            - If time_limit is not a number.
        ValueError
            - If n_jobs is 0 or less than -1.
            - If time_limit is not positive.
            - If n is less than 1 or larger than the number of available qubits.
            - If no connected cluster of n qubits is found (cluster search).

        Notes
        -----
        When a search stops at the time limit, the best layout found so far is used, a warning is issued and is_optimal is set to False. The time limit is checked periodically, so it can be exceeded slightly; the heuristic stage of the cluster search is not time limited.
        """
        if not isinstance(n_jobs, int):
            raise TypeError("n_jobs must be an integer")
        if not isinstance(n, int):
            raise TypeError("n needs to be an integer")
        if time_limit is None:
            time_limit = 60.0
        if not isinstance(time_limit, (int, float)):
            raise TypeError("time_limit must be a float or float-like")
        if n_jobs == 0 or n_jobs < -1:
            raise ValueError("n_jobs must be positive or -1.")
        if time_limit <= 0.0:
            raise ValueError("time_limit cannot be less than or equal to 0")
        if n < 1 or n > len(self.node_weight):
            raise ValueError("Requested qubits are out of bounds")
        if n == 1:
            self.is_optimal = True
            return [max(self.node_weight, key = lambda q: (self.node_weight[q], -q))]
        if self.interaction == INTERACTIONS[1]:
            return self._best_qubit_cluster(n, time_limit, n_jobs)
        if self.interaction == INTERACTIONS[0]:
            path = self._best_qubit_chain(n, time_limit)
            if path is not None:
                return path
            warnings.warn("No qubit chain satisfies the interaction, determining a cluster solution")
            layout = self._best_qubit_cluster(n, time_limit, n_jobs)
            self.is_optimal = False
            return layout

    def _best_qubit_chain(
            self,
            n : int,
            time_limit : float | None
    ) -> list[int] | int:
        """
        Searches the chain of n directly coupled qubits with the highest summed log-fidelity and sets is_optimal.

        The score of a chain is the sum of its qubit weights and of the weights of the couplers between consecutive qubits. All simple paths are explored depth-first from every qubit in ascending order, pruning branches whose score cannot reach the best score found so far.

        Parameters
        ----------
        n : int
            The number of qubits in the chain.
        time_limit : float | None
            Time limit in seconds; None disables it. When it is reached, the search stops, is_optimal is set to False and a warning is issued.

        Returns
        -------
        list[int] | None
            The best chain found, or None if no chain of n qubits was found.
        """
        adjacency = {
            q : sorted(nbs) for q, nbs in self.adjacency.items()
        }
        steps = [
            self.node_weight[b] + self.edge_weight[frozenset((a, b))] for a in adjacency for b in adjacency[a]
        ]
        max_steps = max(steps) if steps else 0.0
        best = {
            "score" : -math.inf,
            "path" : None
        }
        deadline = None if time_limit is None else time.monotonic() + time_limit
        state = {
            "expanded" : 0,
            "stopped" : False
        }

        def direct_path_score(
                path : list[int],
                on_path : set,
                score : float
        ) -> None:
            """Extends the partial chain path (qubit set on_path, summed weight score) depth-first and records the best complete chain of n qubits."""
            if state["stopped"]:
                return
            state["expanded"] += 1
            if deadline is not None and state["expanded"] % 4096 == 0 and time.monotonic() > deadline:
                state["stopped"] = True
                return
            if score + (n - len(path)) * max_steps < best["score"]:
                return
            if len(path) == n:
                if path[0] <= path[-1] and (score > best["score"]) or (score == best["score"] and path < best["path"]):
                        best["score"], best["path"] = score, list(path)
                return
            for nb in adjacency[path[-1]]:
                if nb not in on_path:
                    path.append(nb)
                    on_path.add(nb)
                    direct_path_score(path, on_path, score + self.node_weight[nb] + self.edge_weight[frozenset((path[-2], nb))])
                    path.pop()
                    on_path.discard(nb)

        for start in sorted(adjacency):
            direct_path_score([start], {start}, self.node_weight[start])
        self.is_optimal = not state["stopped"]
        if state["stopped"]:
            warnings.warn("Layout search stopped due to time limit")
        return best["path"]

    def _qubit_chain_order(
            self,
            qubit_cluster : set
    ) -> list[int]:
        """
        Orders the qubits of a connected cluster by a depth-first traversal.

        The traversal starts at the qubit with the fewest neighbours inside the cluster (smallest index on ties) and visits neighbours in ascending order.

        Parameters
        ----------
        qubit_cluster : set
            The qubits of the cluster. Qubits that cannot be reached from the start qubit inside the cluster are not included in the result.

        Returns
        -------
        list[int]
            The qubits in traversal order.
        """
        start = min(qubit_cluster, key = lambda q: (len(self.adjacency[q] & qubit_cluster), q))
        order, stack, seen = [], [start], set()
        while stack:
            q = stack.pop()
            if q in seen:
                continue
            seen.add(q)
            order.append(q)
            stack.extend(sorted(self.adjacency[q] & qubit_cluster - seen, reverse = True))
        return order

    def _qubit_cluster_key(
            self,
            qubit_cluster : set
    ) -> tuple:
        """
        Computes the ranking key of a cluster; a smaller key is a better cluster.

        Parameters
        ----------
        qubit_cluster : set
            The qubits of the cluster (any iterable of qubits).

        Returns
        -------
        tuple
            (hops, -fidelity, sorted qubits as a tuple), using the "all_to_all" layout_cost of the sorted qubits.

        Raises
        ------
        ValueError
            - If a qubit is unavailable or the qubits are not connected (see layout_cost).
        """
        ordered_cluster = sorted(qubit_cluster)
        hops, fidelity = self.layout_cost(ordered_cluster, INTERACTIONS[1])
        return (hops, -fidelity, tuple(ordered_cluster))

    def _device_distances(self) -> tuple[list[int], dict, np.ndarray]:
        """
        Returns the shortest path lengths between all available qubits on the device graph. The result is computed on the first call and cached.

        Returns
        -------
        tuple[list[int], dict, np.ndarray]
            The sorted available qubits (nodes), the mapping of qubit to matrix index, and the int64 distance matrix. Unreachable pairs have the distance len(nodes).
        """
        if not hasattr(self, "_device_distances_cache"):
            nodes = sorted(self.adjacency)
            index = {
                q : i for i, q in enumerate(nodes)
            }
            D = np.full((len(nodes), len(nodes)), len(nodes), dtype=np.int64)
            for q in nodes:
                for v, d in self._induced_distances_device(q).items():
                    D[index[q], index[v]] = d
            self._device_distances_cache = (nodes, index, D)
        return self._device_distances_cache

    def _induced_distances_device(
            self,
            source : int
    ) -> dict:
        """
        Computes the shortest path lengths from a qubit on the full device graph (adjacency), not on an induced subgraph.

        Parameters
        ----------
        source : int
            The source qubit.

        Returns
        -------
        dict[int, int]
            The number of hops from source to every reachable qubit.
        """
        seen = {
            source : 0
        }
        queue = deque([source])
        while queue:
            u = queue.popleft()
            for v in self.adjacency[u]:
                if v not in seen:
                    seen[v] = seen[u] + 1
                    queue.append(v)
        return seen

    def _is_connected(
            self,
            members : set
    ) -> bool:
        """
        Checks whether a set of qubits induces a connected subgraph of the device graph.

        Parameters
        ----------
        members : set
            The qubits to check.

        Returns
        -------
        bool
            True if the qubits are connected or the set is empty, False otherwise.
        """
        if not members:
            return True
        start = next(iter(members))
        seen, stack = {start}, [start]
        while stack:
            for v in self.adjacency[stack.pop()] & members:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return len(seen) == len(members)

    def _local_search(
            self,
            key : tuple,
            max_checks : int = 300
    ) -> tuple:
        """
        Improves a cluster by replacing single qubits until no checked replacement lowers the key.

        A move replaces a member u, whose removal keeps the cluster connected, by a qubit w adjacent to the remaining members. Moves are ranked by the change of the summed device distances and by the difference of the local weights (qubit weight plus couplers to the remaining members) of u and w. Moves that increase the distance sum, or keep it without increasing the local weight, are skipped. The first max_checks moves are evaluated with _qubit_cluster_key and the first one that lowers the key is applied; this repeats until no evaluated move lowers the key.

        Parameters
        ----------
        key : tuple
            The key of the start cluster (see _qubit_cluster_key).
        max_checks : int, optional
            Maximum number of moves evaluated exactly per iteration. Defaults to 300.

        Returns
        -------
        tuple
            The key of the locally optimal cluster.
        """
        _, index, D = self._device_distances()
        members = set(key[2])
        while True:
            row_sum = D[[index[u] for u in members]].sum(axis=0)
            moves = []
            for u in members:
                rest = members - {u}
                if not self._is_connected(rest):
                    continue
                loss = self.node_weight[u] + sum(self.edge_weight[frozenset((u, m))] for m in self.adjacency[u] & rest)
                frontier = set().union(*(self.adjacency[m] for m in rest)) - members
                for w in frontier:
                    d_hops = int(row_sum[index[w]] - D[index[w], index[u]] - row_sum[index[u]])
                    if d_hops > 0:
                        continue
                    gain = self.node_weight[w] + sum(self.edge_weight[frozenset((w, m))] for m in self.adjacency[w] & rest)
                    if d_hops == 0 and gain <= loss:
                        continue
                    moves.append((d_hops, loss - gain, u, w))
            moves.sort()
            for _, _, u, w in moves[:max_checks]:
                candidate = self._qubit_cluster_key((members - {u}) | {w})
                if candidate < key:
                    key, members = candidate, set(candidate[2])
                    break
            else:
                return key

    def _greedy_qubit_clusters(
            self,
            n : int
    ) -> list[tuple]:
        """
        Builds one cluster of n qubits greedily from every available start qubit.

        Starting from the start qubit, the neighbouring qubit with the smallest summed device distance to the chosen qubits (then higher weight, then smaller index) is added until n qubits are chosen. Start qubits whose connected component has fewer than n qubits give no cluster.

        Parameters
        ----------
        n : int
            The number of qubits per cluster.

        Returns
        -------
        list[tuple]
            The sorted, unique keys of the clusters (see _qubit_cluster_key), best first.
        """
        nodes, index, D = self._device_distances()
        keys = set()
        for start in nodes:
            chosen, dist_sum = [start], D[index[start]].astype(np.int64).copy()
            frontier = set(self.adjacency[start])
            while len(chosen) < n and frontier:
                nxt = min(frontier, key = lambda q : (dist_sum[index[q]], -self.node_weight[q], q))
                chosen.append(nxt)
                dist_sum += D[index[nxt]]
                frontier |= self.adjacency[nxt]
                frontier -= set(chosen)
            if len(chosen) == n:
                keys.add(self._qubit_cluster_key(chosen))
        return sorted(keys)

    def _placements(
            self,
            qubit_cluster : tuple,
            limit : int = 200_000
    ) -> set:
        """
        Finds the qubit sets onto which the coupling pattern of a cluster can be placed on the device.

        A placement maps every cluster qubit to a distinct available qubit such that coupled cluster qubits are mapped to coupled qubits (additional couplers between the images are allowed). The placements are enumerated by backtracking.

        Parameters
        ----------
        qubit_cluster : tuple
            The qubits of a connected cluster.
        limit : int, optional
            Maximum number of backtracking steps; the enumeration stops early when it is exceeded. Defaults to 200_000.

        Returns
        -------
        set[frozenset[int]]
            The qubit sets of the placements found.
        """
        members = set(qubit_cluster)
        pattern = {
            u : self.adjacency[u] & members for u in members
        }
        root = max(members, key = lambda u: (len(pattern[u]), -u))
        order, seen = [root], {root}
        for u in order:
            for v in sorted(pattern[u]):
                if v not in seen:
                    seen.add(v)
                    order.append(v)
        position = {
            u : i for i, u in enumerate(order)
        }
        earlier = [
            [v for v in pattern[u] if position[v] < position[u]] for u in order
        ]
        degree = [len(pattern[u]) for u in order]
        images, found, state = [None] * len(order), set(), {"steps" : 0}

        def extend_set(
            i : int,
            used : set
        ) -> None:
            """Assigns an unused qubit to pattern position i and recurses; complete placements are added to found."""
            if state["steps"] > limit:
                return
            state["steps"] += 1
            if i == len(order):
                found.add(frozenset(images))
                return
            if i == 0:
                candidates = sorted(self.adjacency)
            else:
                anchor = images[position[earlier[i][0]]]
                candidates = sorted(self.adjacency[anchor] - used)
            for c in candidates:
                if len(self.adjacency[c]) < degree[i]:
                    continue
                if all(images[position[v]] in self.adjacency[c] for v in earlier[i]):
                    images[i] = c
                    used.add(c)
                    extend_set(i + 1, used)
                    used.discard(c)
            images[i] = None

        extend_set(0, set())
        return found

    def _refine(
            self,
            key : tuple
    ) -> tuple:
        """
        Refines a cluster by evaluating all placements of its coupling pattern (see _placements) and applying the local search to the best one.

        Parameters
        ----------
        key : tuple
            The key of the cluster (see _qubit_cluster_key).

        Returns
        -------
        tuple
            The key of the refined cluster; it is never worse than key.
        """
        best = key
        for placement in self._placements(key[2]):
            if self._is_connected(set(placement)):
                best = min(best, self._qubit_cluster_key(placement))
        return self._local_search(best)

    def _heuristic_qubit_cluster(
            self,
            n : int,
            pool_size : int = 16
    ) -> tuple:
        """
        Finds a good cluster of n qubits heuristically.

        Greedy clusters are built (_greedy_qubit_clusters), the best pool_size of them are improved by the local search (_local_search), and the improved clusters with the lowest number of hops are refined (_refine).

        Parameters
        ----------
        n : int
            The number of qubits.
        pool_size : int, optional
            Number of greedy clusters passed to the local search. Defaults to 16.

        Returns
        -------
        tuple
            The key of the best cluster found (see _qubit_cluster_key).

        Raises
        ------
        ValueError
            - If no connected cluster of n qubits is found.
        """
        pool = self._greedy_qubit_clusters(n)
        if not pool:
            raise ValueError("There are no connected components to qubit {}".format(n))
        improved = sorted({self._local_search(key) for key in pool[:pool_size]})
        best = improved[0]
        for key in improved:
            if key[0] == best[0]:
                best = min(best, self._refine(key))
        return best

    def _qubit_cluster_context(
            self,
            n : int
    ) -> int:
        """
        Precomputes the data used by the exhaustive cluster search.

        Parameters
        ----------
        n : int
            The number of qubits.

        Returns
        -------
        dict
            A dictionary with the keys "nodes", "index" and "D" (see _device_distances), "w_min" (list of length n + 1, where w_min[r] is a lower bound on the summed pairwise device distances of r qubits and 0 for r < 2), "node_w" (array of the qubit weights in the order of nodes) and "best_edge" (the largest coupler weight, 0.0 if there are no couplers).
        """
        nodes, index, D = self._device_distances()
        size = len(nodes)
        nearest = np.sort(D + np.diag(np.full(size, 10**9)), axis=1)
        prefix = np.cumsum(nearest, axis=1)
        w_min = [0] * (n + 1)
        for r in range(2, n + 1):
            w_min[r] = int(math.ceil(np.sort(prefix[:, r - 2])[:r].sum() / 2))
        return {
            "nodes" : nodes,
            "index" : index,
            "D" : D,
            "w_min" : w_min,
            "node_w" : np.array([self.node_weight[q] for q in nodes]),
            "best_edge" : max(self.edge_weight.values()) if self.edge_weight else 0.0
        }

    def _search_tasks(
            self, 
            n : int
    ) -> list[tuple[int, int]]:
        """
        Splits the exhaustive cluster search into independent tasks.

        Task (root, i) covers the connected clusters whose smallest qubit is root and which contain the i-th neighbour of root that is larger than root, but none of the neighbours before it (neighbours ordered by device distance, then index).

        Parameters
        ----------
        n : int
            The number of qubits (not used).

        Returns
        -------
        list[tuple[int, int]]
            The (root, i) tasks.
        """
        nodes, index, D = self._device_distances()
        tasks = []
        for root in nodes:
            extension = sorted((u for u in self.adjacency[root] if u > root), key = lambda q : (D[index[root], index[q]], q))
            tasks.extend((root, i) for i in range(len(extension)))
        return tasks

    def _run_search_tasks(
            self,
            n : int,
            tasks : list,
            incumbent : tuple,
            deadline : float | None
    ) -> tuple:
        """
        Runs an exhaustive branch and bound search over the connected clusters of n qubits covered by the given tasks.

        Each cluster is grown from its smallest qubit and enumerated once. A branch is pruned when a lower bound on its hops and an upper bound on its summed log-fidelity show that it cannot beat the best key found so far. The search stops when the deadline is passed.

        Parameters
        ----------
        n : int
            The number of qubits.
        tasks : list
            The (root, i) tasks to run (see _search_tasks).
        incumbent : tuple
            The key of the best known cluster (see _qubit_cluster_key); only better clusters are recorded.
        deadline : float | None
            Absolute time (time.time()) at which the search stops; None for no limit.

        Returns
        -------
        tuple
            The best key found (incumbent if none is better) and a bool that is True if all tasks were completed before the deadline.
        """
        context = self._qubit_cluster_context(n)
        index, D, w_min = context["index"], context["D"], context["w_min"]
        node_w, best_edge = context["node_w"], context["best_edge"]
        n_pairs = n * (n - 1) // 2
        best = {
            "key" : incumbent
        }
        state = {
            "expanded" : 0,
            "stopped" : False
        }

        def prune(
                members : set,
                dist_sum : np.ndarray,
                pair_sum : float,
                log_fid : float
        ) -> bool:
            """Returns True if the partial cluster members (a list, with summed device distances dist_sum, summed pairwise distance pair_sum and summed log-fidelity log_fid) cannot beat the best key."""
            r = n - len(members)
            outside = dist_sum.astype(np.float64)
            outside[[index[q] for q in members]] = np.inf
            cross = np.partition(outside, r - 1)[:r].sum()
            hops_lb = pair_sum + cross + w_min[r] - n_pairs
            fid_ub = log_fid + np.sort(node_w[np.isfinite(outside)])[-r:].sum() + r * best_edge
            return hops_lb > best["key"][0] or (hops_lb == best["key"][0] and -fid_ub > best["key"][1] + 1e-12)

        def extend(
                members : set,
                extension : list | set,
                root : set,
                neighbourhood : set,
                dist_sum : np.ndarray,
                pair_sum : float,
                log_fid : float
        ) -> None:
            """Adds the qubits of extension one at a time to the partial cluster members (a list; root is the int smallest qubit) and recurses, recording complete clusters of n qubits that beat the best key."""
            if state["stopped"]:
                return
            state["expanded"] += 1
            if deadline is not None and state["expanded"] % 1024 == 0 and time.time() > deadline:
                state["stopped"] = True
                return
            if len(members) == n:
                key = self._qubit_cluster_key(members)
                if key < best["key"]:
                    best["key"] = key
                return
            if prune(members, dist_sum, pair_sum, log_fid):
                return
            extension = sorted(extension, key = lambda q : (dist_sum[index[q]], q))
            while extension:
                w = extension.pop(0)
                new_extension = set(extension) | {u for u in self.adjacency[w] if u > root and u not in neighbourhood}
                new_log_fid = log_fid + self.node_weight[w] + sum(
                    self.edge_weight[frozenset((w, m))] for m in members if m in self.adjacency[w]
                )
                extend(
                    members + [w],
                    new_extension,
                    root,
                    neighbourhood | self.adjacency[w],
                    dist_sum + D[index[w]],
                    pair_sum + int(dist_sum[index[w]]),
                    new_log_fid
                )

        for root, i in tasks:
            first = sorted((u for u in self.adjacency[root] if u > root), key = lambda q : (D[index[root], index[q]], q))
            w = first[i]
            neighbourhood = self.adjacency[root] | {root}
            extension = set(first[i + 1:]) | {u for u in self.adjacency[w] if u > root and u not in neighbourhood}
            extend(
                [root, w],
                extension,
                root, 
                neighbourhood | self.adjacency[w] | {w},
                D[index[root]] + D[index[w]],
                int(D[index[root], index[w]]),
                self.node_weight[root] + self.node_weight[w] + self.edge_weight[frozenset((root, w))]
            )
            if state["stopped"]:
                break
        return best["key"], not state["stopped"]

    def _best_qubit_cluster(
            self,
            n : int, 
            time_limit : float | None,
            n_jobs : int
    ) -> list[int]:
        """
        Finds the most compact connected cluster of n qubits and sets is_optimal.

        A heuristic cluster (_heuristic_qubit_cluster) is the incumbent of the exhaustive search (_run_search_tasks). If the search stops at the time limit, is_optimal is set to False, a warning is issued and a better cluster found by the search is refined (_refine).

        Parameters
        ----------
        n : int
            The number of qubits.
        time_limit : float | None
            Time limit in seconds for the exhaustive search; None disables it.
        n_jobs : int
            Number of parallel joblib workers; -1 uses all CPU cores available to the process. With more than one worker, the tasks are split into 4 * n_jobs chunks.

        Returns
        -------
        list[int]
            The cluster qubits in the order of _qubit_cluster_order.

        Raises
        ------
        ValueError
            - If no connected cluster of n qubits is found.
        """
        best = self._heuristic_qubit_cluster(n)
        self.is_optimal = False
        deadline = None if time_limit is None else time.time() + time_limit
        tasks = self._search_tasks(n)
        if n_jobs == 1:
            results = [
                self._run_search_tasks(n, tasks, best, deadline)
            ]
        else:
            if n_jobs == -1:
                n_jobs = len(os.sched_getaffinity(0))
            chunks = [tasks[k::n_jobs * 4] for k in range(n_jobs * 4)]
            results = Parallel(n_jobs = n_jobs)(delayed(
                self._run_search_tasks)(n, chunk, best, deadline) for chunk in chunks if chunk
            )
        searched = min([best] + [key for key, _ in results])
        self.is_optimal = all(done for _, done in results)
        if not self.is_optimal and searched < best:
            searched = self._refine(searched)
        best = min(best, searched)
        if not self.is_optimal:
            warnings.warn(f"Search Limit Reached, layout optimality unproven")
        return self._qubit_cluster_order(list(best[2]))

    def _qubit_cluster_order(
            self,
            qubit_cluster : list[int]
    ) -> list[int]:
        """
        Orders the qubits of a cluster (see _qubit_chain_order).

        Parameters
        ----------
        qubit_cluster : list[int]
            The qubits of the cluster.

        Returns
        -------
        list[int]
            The qubits in depth-first order, starting from a qubit with the fewest neighbours inside the cluster.
        """
        return self._qubit_chain_order(set(qubit_cluster))