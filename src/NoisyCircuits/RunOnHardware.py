# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module contains the `RunOnHardware` class which allows users to run quantum circuits on IBM Quantum Hardware. The class provides methods to create circuits (according to hardware requirements), set them up for execution, submit them to the hardware, check job status, cancel jobs, and retrieve results. IBM Quantum's Qiskit Runtime Service is utilized for backend communication and job management. The retrieved results are formatted as probability distributions from little Endian format to big Endian format for easy analysis.

Example usage:
    >>> from NoisyCircuits.RunOnHardware import RunOnHardware
    >>> from NoisyCircuits.QuantumCircuit import QuantumCircuit
    >>> circuit = QuantumCircuit(num_qubits=2, noise_model=noise_model) # noise model of the same device (here a Heron QPU)
    >>> circuit.H(qubit=0)
    >>> circuit.CX(control=0, target=1)
    >>> runner = RunOnHardware(token=your_token, backend="ibm_fez", shots=1024)
    >>> runner.create_circuits(circuit=circuit, measure_qubits=[0, 1])
    >>> runner.setup_circuits()
    >>> job_id = runner.run()
    Job ID: ...
    >>> runner.status(job_id=job_id)
    'DONE'
    >>> results = runner.get_results(job_id=job_id) # one array per circuit
    >>> simulated = circuit.execute(qubits=[0, 1], num_trajectories=100, num_cores=2)
    >>> results[0] # measured distribution of the first circuit (values vary between runs)
    array([0.48632812, 0.01953125, 0.02734375, 0.46679688])

It should be noted that the IBM Quantum backends have a maximum limit of 10,000,000 circuit executions per job submission. Users should ensure that the product of the number of circuits and shots does not exceed this limit to avoid job submission errors.
"""
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit import QuantumCircuit
from qiskit.circuit.library import ECRGate as ecr
from qiskit.transpiler import generate_preset_pass_manager
from NoisyCircuits.QuantumCircuit import QuantumCircuit as NoisyCircuitsQuantumCircuit
import numpy as np


class RunOnHardware:
    """
    A class to run quantum circuits on IBM Quantum Hardware.

    Parameters
    -----------
    token : str
        IBM Quantum token.
    backend : str
        Backend name.
    shots : int
        Number of shots.
    
    Raises
    ------
    TypeError: 
        - When the token, backend or shots are not of the expected type -> (str, str, int) respectively.
    ValueError:
        - When the token, backend or shots are not provided.
        - When the shots are less than or equal to zero.
        - When the backend is not available.
    """
    def __init__(self,
                 token:str=None,
                 backend:str=None,
                 shots:int=None):
        """
        Initialize the RunOnHardware class.
        """
        if token is None:
            raise ValueError("Please provide your IBM Quantum token.")
        if backend is None:
            raise ValueError("Please provide a backend name.")
        if shots is None:
            raise ValueError("Please provide the number of shots.")
        if not isinstance(token, str):
            raise TypeError("The token must be a string.")
        if not isinstance(backend, str):
            raise TypeError("The backend name must be a string.")
        if not isinstance(shots, int):
            raise TypeError("The number of shots must be an integer.")
        if shots <= 0:
            raise ValueError("The number of shots must be a positive integer.")
        self.backend = backend
        self.shots = shots
        self.service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
        backend_list = [backend.name for backend in self.service.backends()]
        if self.backend not in backend_list:
            raise ValueError(f"The backend '{self.backend}' is not available. Please check your IBM Quantum account.")
        self.circuit_list = []
        self.qubit_list_per_circuit = []
    
    def create_circuits(self,
                       circuit:NoisyCircuitsQuantumCircuit=None,
                       measure_qubits:list[int]=None)->None:
        """
        Method that converts the fully decomposed circuit into a qiskit circuit for IBM Hardware execution and adds it to the circuit list. The circuit's qubit layout (``circuit.qubit_layout``) is stored as well and used as the initial layout in setup_circuits(), so the circuit runs on the same physical qubits as the noise model. Can be called several times to collect several circuits for one job.

        Parameters
        -----------
        circuit : NoisyCircuits.QuantumCircuit.QuantumCircuit
            The quantum circuit to add in qiskit version.
        measure_qubits : list[int]
            The list of logical qubits to measure. Classical bit i holds the result of measure_qubits[i].
        
        Raises
        ------
        TypeError:
            - When the circuit is not of the expected type -> NoisyCircuits.QuantumCircuit.
            - When the measure_qubits is not of the expected type -> list.
            - When the elements of measure_qubits are not of the expected type -> int.
        ValueError:
            - When the circuit is not provided.
            - When the circuit is empty.
            - When the measure_qubits contain invalid qubit indices.
            - When the circuit contains a gate that cannot be converted (only x, sx, rz, rx, ecr, cz and rzz are supported, e.g. "unitary" is not).
        """
        if circuit is None:
            raise ValueError("Please provide a QuantumCircuit object.")
        if not isinstance(circuit, NoisyCircuitsQuantumCircuit):
            raise TypeError("The circuit must be a QuantumCircuit object.")
        if not isinstance(measure_qubits, list):
            raise TypeError("The measure_qubits must be a list of integers.")
        if not all(isinstance(q, int) for q in measure_qubits):
            raise TypeError("All elements in measure_qubits must be integers.")
        if np.max(measure_qubits) >= circuit.num_qubits or np.min(measure_qubits) < 0:
            raise ValueError("The measure_qubits contain invalid qubit indices.")
        instructions = circuit.instruction_list
        if len(instructions) == 0:
            raise ValueError("The circuit is empty.")
        qc = QuantumCircuit(circuit.num_qubits, len(measure_qubits))
        instruction_map = {
            "x" : lambda p, q: qc.x(q[0]),
            "sx": lambda p, q: qc.sx(q[0]),
            "rz": lambda p, q: qc.rz(p, q[0]),
            "rx": lambda p, q: qc.rx(p, q[0]),
            "ecr": lambda p, q: qc.append(ecr(), [q[0], q[1]]),
            "cz": lambda p, q: qc.cz(q[0], q[1]),
            "rzz": lambda p, q: qc.rzz(p, q[0], q[1])
        }
        self.qubit_list_per_circuit.append(list(circuit.qubit_layout))
        for inst in instructions:
            gate, qubits, params = inst
            try:
                instruction_map[gate](params, qubits)
            except KeyError:
                raise ValueError(f"The gate '{gate}' is not supported on the backend '{self.backend}'. Please check the backend's basis gates.")
        qc.measure(measure_qubits, list(range(len(measure_qubits))))
        self.circuit_list.append(qc)
    
    def setup_circuits(self)->None:
        """
        Method that transpiles every circuit in the circuit list to an ISA circuit of the backend (preset pass manager with optimization_level 0 and the stored qubit layout as initial_layout). The PUBs are formed from these circuits in run(). Replaces the previously transpiled circuits.
        """
        self.isa_circuits = []
        for circuit, layout in zip(self.circuit_list, self.qubit_list_per_circuit):
            pass_manager = generate_preset_pass_manager(
                backend = self.service.backend(self.backend),
                optimization_level=0,
                initial_layout=layout
            )
            self.isa_circuits.append(pass_manager.run(circuit))

    def reset_circuits(self)->None:
        """
        Method that clears the circuits and qubit layouts collected by create_circuits(). Call setup_circuits() again after adding new circuits.
        """
        self.circuit_list = []
        self.qubit_list_per_circuit = []
    
    def run(self)->str:
        """
        Method that submits the transpiled circuits of setup_circuits() as one batch of PUBs to the IBM Hardware (SamplerV2 with the given number of shots). Prints and stores the job id.

        Returns
        -------
        str 
            Returns the Job Id for the submitted batch of PUBs for retrieval.

        Raises
        ------
        ValueError: 
            When the maximum circuit execution limit of 10,000,000 (number of circuits times shots) is exceeded.
        AttributeError:
            When setup_circuits() has not been called.
        """
        sampler = Sampler(mode=self.service.backend(self.backend))
        if len(self.isa_circuits) * self.shots > 10_000_000:
            raise ValueError(f"Maximum circuit executions exceeded. Current setup is {self.shots * len(self.isa_circuits)}/{10_000_000} executions.")
        job = sampler.run(self.isa_circuits, shots=self.shots)
        self.job_id = job.job_id()
        print(f"Job ID: {self.job_id}")
        return self.job_id
    
    def status(self,
               job_id:str=None)->str:
        """
        Method that retrieves the status of the submitted job.

        Parameters
        -----------
        job_id : str, optional
            The Job Id for the submitted batch of PUBs. If not provided, the job id stored in the object is used (set by run() or by the last job_id passed to status(), cancel() or get_results()). A given job_id replaces the stored one.

        Returns
        -------
        str
            The status of the submitted job.
        
        Raises
        ------
        TypeError
            When the job_id is not of the expected type -> str.
        ValueError
            When job_id is not provided and no job id is stored in the object (no job was submitted with run() and no job_id was passed before).
        """
        if job_id is not None:
            if not isinstance(job_id, str):
                raise TypeError("The job_id must be a string.")
            self.job_id = job_id
        if job_id is None and not hasattr(self, 'job_id'):
            raise ValueError("Please provide a job_id as the class object does not hold any job id.")
        job = self.service.job(self.job_id)
        return job.status()
    
    def cancel(self,
               job_id:str=None)->None:
        """
        Method to cancel the submitted job.

        Parameters
        ----------
        job_id : str, optional
            The Job Id for the submitted batch of PUBs. If not provided, the job id stored in the object is used (set by run() or by the last job_id passed to status(), cancel() or get_results()). A given job_id replaces the stored one.

        Raises
        ------
        TypeError
            When the job_id is not of the expected type -> str.
        ValueError
            When job_id is not provided and no job id is stored in the object (no job was submitted with run() and no job_id was passed before).

        Notes
        -----
        Exceptions raised while cancelling the job are caught and printed, not raised.
        """
        if job_id is not None:
            if not isinstance(job_id, str):
                raise TypeError("The job_id must be a string.")
            self.job_id = job_id
        if job_id is None and not hasattr(self, 'job_id'):
            raise ValueError("Please provide a job_id as the class object does not hold any job id.")
        job = self.service.job(self.job_id)
        try:
            job.cancel()
        except Exception as e:
            print(f"An error occurred while cancelling the job: {e}")

    def get_results(self,
                    job_id:str=None
                )->list[np.ndarray]:
        """
        Method that retrieves the results of the submitted job.

        Parameters
        -----------
        job_id : str, optional
            The Job Id for the submitted batch of PUBs. If not provided, the job id stored in the object is used (set by run() or by the last job_id passed to status(), cancel() or get_results()). A given job_id replaces the stored one.
        
        Returns
        -------
        list[np.ndarray]
            One probability array per circuit, in the order the circuits were added. Each array has length 2**len(measure_qubits), holds the counts divided by the number of shots and is big-endian in the given order of measure_qubits (measure_qubits[0] is the most significant bit; unlike the simulators, the qubits are not sorted).
        
        Raises
        ------
        TypeError
            When the job_id is not of the expected type -> str.
        ValueError
            When job_id is not provided and no job id is stored in the object (no job was submitted with run() and no job_id was passed before).
        """
        if job_id is not None:
            if not isinstance(job_id, str):
                raise TypeError("The job_id must be a string.")
            self.job_id = job_id
        if job_id is None and not hasattr(self, 'job_id'):
            raise ValueError("Please provide a job_id as the class object does not hold any job id.")
        job = self.service.job(self.job_id)
        result = job.result()
        counts_list = [pub.join_data().get_counts() for pub in result]
        result_array_list = []
        for counts_dict in counts_list:
            num_bits = 2**len(next(iter(counts_dict)))
            result_array = np.zeros(num_bits, dtype=float)
            for key in counts_dict.keys():
                location = str(key)[::-1]
                location = int(location, 2)
                result_array[location]  = counts_dict[key] / self.shots
            result_array_list.append(result_array)
        return result_array_list