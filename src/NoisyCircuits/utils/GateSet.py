"""
This module holds the basis gate sets of the supported QPUs and lets users register their own.

``DEFAULT_GATE_SET`` maps a lower-case QPU name to its entry::

    {qpu_name: {"basis_gates": [[single-qubit gates], [two-qubit gates]],
                "gate_decomposition": Decomposition subclass or None}}

The defaults are ``"eagle"`` (``[["x", "sx", "rz"], ["ecr"]]``, `EagleDecomposition`) and ``"heron"`` (``[["x", "sx", "rz", "rx"], ["rzz", "cz"]]``, `HeronDecomposition`). The ``gate_decomposition`` class is instantiated with the keyword arguments described in the Notes of `Decomposition`. With ``None``, QuantumCircuit warns that circuits cannot be built gate by gate; they can still be imported from OpenQASM or Qiskit.

The gate set active in the current context is stored in a ``ContextVar``. `get_map` returns it, `use_basis_gate_set` replaces it inside a ``with`` block, and the module-level object ``basis_gate_set`` (a `_BasisGateSetProxy`, re-exported by ``NoisyCircuits.utils``) gives read-only, dict-like access to it. QuantumCircuit reads the active set when it is constructed.

Example:
    >>> from NoisyCircuits.utils.GateSet import use_basis_gate_set
    >>> with use_basis_gate_set({"my_qpu": {"basis_gates": [["x", "sx", "rz"], ["cz"]], "gate_decomposition": None}}):
    ...     circuit = QuantumCircuit(num_qubits=3, noise_model=my_noise_model, backend_qpu_type="my_qpu")
"""
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from .EagleDecomposition import EagleDecomposition
from .HeronDecomposition import HeronDecomposition


DEFAULT_GATE_SET = {
    "eagle" : {
        "basis_gates" : [["x", "sx", "rz"], ["ecr"]],
        "gate_decomposition" : EagleDecomposition
    },
    "heron" : {
        "basis_gates" : [["x", "sx", "rz", "rx"], ["rzz", "cz"]],
        "gate_decomposition" : HeronDecomposition
    }
}

_basis_gate_set : ContextVar[dict] = ContextVar(
    "basis_gate_set",
    default = DEFAULT_GATE_SET
)

def get_map() -> dict:
    """
    Returns the basis gate set active in the current context.

    Returns
    -------
    dict
        The active gate set (``DEFAULT_GATE_SET`` unless changed by `use_basis_gate_set`), in the format described in the module docstring.
    """
    return _basis_gate_set.get()

@contextmanager
def use_basis_gate_set(
    custom_set : dict,
    merge : bool = True
):
    """
    Context manager that activates a custom basis gate set inside a ``with`` block and restores the previous one on exit.

    The set is read when a QuantumCircuit is constructed: circuits must be created inside the ``with`` block, and circuits created there keep their basis gates and gate decomposition after the block ends.

    Parameters
    ----------
    custom_set : dict
        Gate set entries in the format described in the module docstring. Keys must be lower-case, as QuantumCircuit lower-cases ``backend_qpu_type``.
    merge : bool
        If True, custom_set is merged with ``DEFAULT_GATE_SET`` (not with the currently active set); entries with the same key replace the default ones. If False, custom_set replaces the gate set completely. Defaults to True.

    Notes
    -----
    Not re-exported by ``NoisyCircuits.utils``; import it from ``NoisyCircuits.utils.GateSet``.
    """
    new_gate_set = {**DEFAULT_GATE_SET, **custom_set} if merge else custom_set
    token = _basis_gate_set.set(new_gate_set)
    try:
        yield
    finally:
        _basis_gate_set.reset(token)

class _BasisGateSetProxy:
    """
    Read-only, dict-like view of the basis gate set active in the current context (see `get_map`). Every access reads the active set again, so the module-level instance ``basis_gate_set`` follows `use_basis_gate_set`.
    """
    def __getitem__(
            self, 
            key : str
        ) -> dict:
        """
        Returns the entry of a QPU.

        Parameters
        ----------
        key : str
            Lower-case QPU name.

        Returns
        -------
        dict
            The entry with the keys ``"basis_gates"`` and ``"gate_decomposition"``.

        Raises
        ------
        KeyError
            If the QPU is not in the active gate set.
        """
        return get_map()[key]

    def __contains__(
            self,
            key : str
        ) -> str:
        """
        Checks whether a QPU is in the active gate set.

        Parameters
        ----------
        key : str
            Lower-case QPU name.

        Returns
        -------
        bool
            True if the QPU is in the active gate set.
        """
        return key in get_map()

    def keys(self) -> list[str]:
        """
        Returns the QPU names of the active gate set.

        Returns
        -------
        dict_keys
            The keys of the active gate set (a dict view, not a list).
        """
        return get_map().keys()

    def values(self)->Iterable:
        """
        Returns the entries of the active gate set.

        Returns
        -------
        dict_values
            The values of the active gate set.
        """
        return get_map().values()

    def items(self)->Iterable:
        """
        Returns the (QPU name, entry) pairs of the active gate set.

        Returns
        -------
        dict_items
            The items of the active gate set.
        """
        return get_map().items()

    def __iter__(self) -> Iterator:
        """
        Returns an iterator over the QPU names of the active gate set.

        Returns
        -------
        Iterator
            Iterator over the keys of the active gate set.
        """
        return iter(get_map())

    def __len__(self) -> int:
        """
        Returns the number of QPUs in the active gate set.

        Returns
        -------
        int
            The number of entries.
        """
        return len(get_map())

    def __repr__(self) -> str:
        """
        Returns the representation of the active gate set.

        Returns
        -------
        str
            ``repr`` of the active gate set dictionary.
        """
        return repr(get_map())

basis_gate_set = _BasisGateSetProxy()