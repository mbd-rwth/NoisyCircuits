/**
 * This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026
 * 
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.
 */

/**
 * This source code provides the functionality required to execute quantum circuit simulations from python through the NoisyCircuits library within a distributed memory environment.
 */

#include "Executor.hpp"
#include "TypeDefs.hpp"
#include "NoiseParser.hpp"


/**
 * Function that converts the python instruction list into ItemEntry objects
 *
 * Inputs:
 *      instructions : py::list
 *          List of instruction tuples (gate_name, qubits, parameter); for "unitary" the third entry is the matrix
 *
 * Returns:
 *      std::list<ItemEntry>
 *          Instructions in circuit order. For "unitary" the matrix is copied as complex128, params is -1.0 and the qubit list is reversed
 *          for the C++ kernels, so that the first listed qubit is the most significant bit of the matrix
 */
static inline std::list<ItemEntry> parse_instructions(py::list instructions){
    std::list<ItemEntry> instruction_list;
    for (auto item : instructions){
        auto item_tuple = item.cast<py::tuple>();
        ItemEntry entry;
        entry.gate_name = item_tuple[0].cast<std::string>();
        std::vector<std::size_t> apply_to_qubits = item_tuple[1].cast<std::vector<std::size_t>>();
        if (entry.gate_name == "unitary"){
            py::array unitary_matrix_array = py::cast<py::array>(item_tuple[2]);
            auto arr = py::array_t<complex128, py::array::c_style | py::array::forcecast>(unitary_matrix_array);
            auto a = arr.unchecked<-1>();
            matrix U(a.shape(0), std::vector<complex128>(a.shape(1)));
            std::size_t dim = a.shape(0);
            for (std::size_t i = 0; i < dim; ++i){
                #pragma GCC unroll 2
                for (std::size_t j = 0; j < dim; ++j){
                    U[i][j] = a(i, j);
                }
            }
            entry.unitary_matrix = U;
            entry.params = -1.0;
            std::reverse(apply_to_qubits.begin(), apply_to_qubits.end());
            entry.qubits = apply_to_qubits;
        }
        else {
            entry.unitary_matrix = {};
            entry.qubits = apply_to_qubits;
            entry.params = item_tuple[2].cast<double>();
        }
        instruction_list.push_back(entry);
    }
    return instruction_list;
}

/**
 * Function that converts the python single qubit noise dictionary with parse_single_qubit_noise
 *
 * Inputs:
 *      single_qubit_instructions : py::dict
 *          Single qubit noise dictionary from python
 *
 * Returns:
 *      std::vector<noise_map>
 *          Noise map per qubit (see parse_single_qubit_noise)
 */
static inline std::vector<noise_map> get_single_qubit_instructions(py::dict single_qubit_instructions){
    std::vector<noise_map> noise_instructions = parse_single_qubit_noise(single_qubit_instructions);
    return noise_instructions;
}

/**
 * Function that converts the python two qubit noise dictionary with parse_two_qubit_noise
 *
 * Inputs:
 *      two_qubit_instructions : py::dict
 *          Two qubit noise dictionary from python
 *
 * Returns:
 *      noise_map2q
 *          Kraus operators per gate name and qubit pair
 */
static inline noise_map2q get_two_qubit_instructions(py::dict two_qubit_instructions){
    noise_map2q noise_instructions = parse_two_qubit_noise(two_qubit_instructions);
    return noise_instructions;
}

/**
 * Function that hands a vector to python as a 1D numpy array without copying the data
 *
 * Inputs:
 *      values : std::vector<double>&&
 *          Vector to move into the array
 *
 * Returns:
 *      py::array_t<double>
 *          Array of dtype float64 that views the moved vector; a capsule owns the vector and frees it when the array is released
 */
py::array_t<double> to_numpy(std::vector<double>&& values){
    auto* held = new std::vector<double>(std::move(values));
    py::capsule owner(held, [](void* p){
        delete static_cast<std::vector<double>*>(p);
    });
    return py::array_t<double>(
        static_cast<py::ssize_t>(held->size()),
        held->data(),
        owner
    );
}

/**
 * Function that runs the MCWF simulation over all ranks of MPI_COMM_WORLD with rank 0 as root
 *
 * Collective: every rank must call it (after initialize_mpi). The inputs are only parsed on rank 0 and broadcast by execute;
 * the GIL is released during the simulation.
 *
 * Inputs:
 *      instructions : py::list
 *          List of instruction tuples (gate_name, qubits, parameter or matrix), read on rank 0 (see parse_instructions)
 *      single_qubit_instructions : py::dict
 *          Single qubit noise dictionary, read on rank 0
 *      two_qubit_instructions : py::dict
 *          Two qubit noise dictionary, read on rank 0
 *      num_qubits : std::size_t
 *          Total number of qubits in the circuit
 *      total_trajectories : int
 *          Total number of trajectories over all ranks (read on rank 0)
 *      num_threads : const unsigned int
 *          Number of OpenMP threads per rank
 *
 * Returns:
 *      py::array_t<double>
 *          On rank 0: the trajectory-averaged probability of every basis state (2^num_qubits entries). On the other ranks: an empty array
 *
 * Throws:
 *      std::invalid_argument (ValueError in python)
 *          - The circuit is empty or contains an unsupported gate (raised on every rank by execute)
 */
py::array_t<double> simulate_circuit(py::list instructions, py::dict single_qubit_instructions, py::dict two_qubit_instructions, std::size_t num_qubits, int total_trajectories, cuint num_threads){
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::list<ItemEntry> instruction_list;
    std::vector<noise_map> single_qubit_noise_instructions;
    noise_map2q two_qubit_noise_instructions;
    if (rank == 0){
        instruction_list = parse_instructions(instructions);
        single_qubit_noise_instructions = get_single_qubit_instructions(single_qubit_instructions);
        two_qubit_noise_instructions = get_two_qubit_instructions(two_qubit_instructions);
    }
    std::vector<double> final_result;
    {
        py::gil_scoped_release release;
        final_result = execute(instruction_list, single_qubit_noise_instructions, two_qubit_noise_instructions, num_qubits, total_trajectories, num_threads, 0, MPI_COMM_WORLD);
    }
    return to_numpy(std::move(final_result));
}

/**
 * Binder for syncing C++ code as a shared library to python (module simulator_mpi).
 */
PYBIND11_MODULE(simulator_mpi, m){
    m.doc() = "Module for simulating quantum circuits with noise using the Monte-Carlo Wavefunction method in an MPI Setup.";

    // initialize_mpi(): MPI_Init_thread with MPI_THREAD_FUNNELED unless MPI is already initialised
    m.def("initialize_mpi", [](){
        int initialized = 0;
        MPI_Initialized(&initialized);
        if (!initialized){
            int initialization = 0;
            MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &initialization);
        }
    }, "Initialize MPI with safety in-built for multiple calls to initialization");

    // finalize_mpi(): MPI_Barrier on MPI_COMM_WORLD and MPI_Finalize unless MPI is already finalised (collective)
    m.def("finalize_mpi", [](){
        int finalized = 0;
        MPI_Finalized(&finalized);
        if (!finalized){
            MPI_Barrier(MPI_COMM_WORLD);
            MPI_Finalize();
        }
    }, "Close MPI session with safety built in for multiple calls");

    // abort_mpi(error_code=1): MPI_Abort on MPI_COMM_WORLD with error_code if MPI is initialised and not finalised; otherwise does nothing
    m.def("abort_mpi", [](int error_code){
        int initialized = 0;
        int finalized = 0;
        MPI_Initialized(&initialized);
        MPI_Finalized(&finalized);
        if (initialized && !finalized){
            MPI_Abort(MPI_COMM_WORLD, error_code);
        }
    }, "Abort MPI Ranks on error out in rank 0", py::arg("error_code") = 1);

    // get_mpi_rank() -> int: rank of this process in MPI_COMM_WORLD
    m.def("get_mpi_rank", [](){
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        return rank;
    }, "Get the rank of the process");

    // get_mpi_size() -> int: number of ranks in MPI_COMM_WORLD
    m.def("get_mpi_size", [](){
        int size = 0;
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        return size;
    }, "Get the total number of ranks in the MPI Session");

    // simulate_circuit(...) -> numpy.ndarray: see simulate_circuit above
    m.def("simulate_circuit", &simulate_circuit, "Run the MCWF Simulation in an MPI Session", py::arg("instructions"), py::arg("single_qubit_instructions"), py::arg("two_qubit_instructions"), py::arg("num_qubits"), py::arg("total_trajectories"), py::arg("num_threads"));
}