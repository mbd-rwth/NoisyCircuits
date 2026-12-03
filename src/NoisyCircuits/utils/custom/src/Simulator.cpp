/**
 * This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026
 * 
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.
 */

/**
 * This source code provides the functionality required to execute quantum circuit simulations from python through the NoisyCircuits library within a shared memory environment.
 */

#include "TypeDefs.hpp"
#include "NoiseParser.hpp"
#include "QuantumGates.hpp"
#include "NoiseApplication.hpp"
#include "FunctionMapper.hpp"
#include "CacheBlocker.hpp"
#include "GroupTrajectories.hpp"



/**
 * Function that inplace evolves the state of a quantum circuit using the pure statevector simulation
 *
 * The function sets state[0] = 1 and applies all instructions. From MIN_CACHE_BLOCKING_QUBITS (20) qubits on, the gates are applied with
 * cache blocking (choose_block_qubits, apply_gates_blocked); smaller states apply the gate functions one after another on the full statevector.
 * 
 * Inputs:
 *      instruction_list : const std::vector<ItemEntry>&
 *          Reference to the vector containing the quantum circuit instructions
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      state : complex128*
 *          Pointer to the statevector of 2^num_qubits entries; must be zero on entry (the initial state |0...0> is set here)
 *      return_state : bool
 *          If true, state holds the final statevector; if false, each entry is replaced by its probability (real part, imaginary part 0)
 *      thread_count : const unsigned int
 *          Total number of threads to distribute the computation
 * 
 * Returns:
 *      None
 *
 * Throws:
 *      std::invalid_argument
 *          - An instruction's gate is not supported (resolve_gate_functions)
 */
void pure_state_solver(const std::vector<ItemEntry>& instruction_list, const std::size_t num_qubits, complex128* __restrict__ state, bool return_state, cuint thread_count){
    const std::vector<GateFunction> gate_functions = resolve_gate_functions(instruction_list);
    state[0] = complex128(1.0, 0.0);
    const std::size_t block_qubits = choose_block_qubits(num_qubits, thread_count);
    if (block_qubits > 0){
        apply_gates_blocked(instruction_list, gate_functions, num_qubits, state, block_qubits, thread_count);
    }
    else{
        for (std::size_t g = 0; g < instruction_list.size(); ++g){
            const ItemEntry& instruction = instruction_list[g];
            const std::vector<std::size_t>& qubits = instruction.qubits;
            gate_functions[g](state, qubits[0], second_qubit(qubits), num_qubits, instruction.params, instruction.unitary_matrix, qubits, thread_count);
        }
    }
    if (!return_state){
        const std::size_t dim = std::size_t{1} << num_qubits;
        #pragma omp parallel for num_threads(thread_count) if(dim >= (MIN_PARALLEL_GROUPS << 1))
        for (std::size_t i = 0; i < dim; i++){
            const complex128 amplitude = state[i];
            state[i] = complex128(amplitude.real() * amplitude.real() + amplitude.imag() * amplitude.imag(), 0.0);
        }
    }
}


/**
 * Function that runs a single trajectory of the Monte-Carlo Wavefunction method on one thread and returns its probabilities
 *
 * The trajectory starts from |0...0>. Noisy instructions are applied with apply_noise_gate, noiseless ones with their gate function.
 * Currently unused: the solvers run their trajectories with run_grouped_trajectories (GroupTrajectories.hpp).
 * 
 * Inputs:
 *      instruction_list : const std::vector<ItemEntry>&
 *          Reference to the instructions to build and execute the quantum circuit
 *      gate_functions : const std::vector<GateFunction>&
 *          Function that applies the gate of each instruction
 *      noise_instructions : const std::vector<NoiseInstruction>&
 *          Reference to the kraus channel and gate matrix of each instruction
 *      num_qubits : const std::size_t
 *          Total number of qubits in the system
 *      seed : const unsigned int
 *          Seed of the trajectory's RNG engine (std::mt19937_64)
 * 
 * Returns:
 *      std::vector<complex128>
 *          2^num_qubits entries; the real part of entry i is the probability |psi_i|^2 of the final trajectory state, the imaginary part is 0
 */
std::vector<complex128> single_trajectory(const std::vector<ItemEntry>& instruction_list, const std::vector<GateFunction>& gate_functions, const std::vector<NoiseInstruction>& noise_instructions, const std::size_t num_qubits, cuint seed){
    std::mt19937_64 trajectory_engine(seed);
    std::vector<complex128> trajectory_state(std::size_t{1} << num_qubits, 0.0);
    trajectory_state[0] = complex128(1.0, 0.0);
    for (std::size_t g = 0; g < instruction_list.size(); ++g){
        const ItemEntry& instruction = instruction_list[g];
        const std::vector<std::size_t>& qubits = instruction.qubits;
        const std::size_t q2 = second_qubit(qubits);
        const KrausChannel& channel = *noise_instructions[g].channel;
        if (channel.num_targets > 0){
            apply_noise_gate(trajectory_state.data(), qubits[0], q2, num_qubits, noise_instructions[g].gate.data(), channel, trajectory_engine);
        }
        else {
            gate_functions[g](trajectory_state.data(), qubits[0], q2, num_qubits, instruction.params, instruction.unitary_matrix, qubits, 1);
        }
    }
    for (std::size_t i = 0; i < trajectory_state.size(); ++i){
        const complex128 amp = trajectory_state[i];
        trajectory_state[i] = complex128(amp.real() * amp.real() + amp.imag() * amp.imag());
    }
    return trajectory_state;
}

/**
 * Function that performs the Monte-Carlo Wavefunction method to approximate the density matrix simulation of a given quantum circuit with noise
 *
 * Builds the noise plan, chooses the number of threads per trajectory (auto_group_size, fit_group_size) and runs all trajectories with
 * monte_carlo_wavefunction_grouped (seeds 42 + t for trajectory t).
 * 
 * Inputs:
 *      instruction_list : const std::vector<ItemEntry>&
 *          Reference to the list of instructions required to build and execute the quantum circuit
 *      state : complex128*
 *          Output array of 2^num_qubits entries; the trajectory-averaged probability of basis state i is added (+=) to the real part of state[i],
 *          so the array must be zero on entry
 *      single_qubit_instructions : const std::vector<noise_map>&
 *          Reference to the set of single qubit noise instructions
 *      two_qubit_instructions : const noise_map2q&
 *          Reference to the set of two qubit noise instructions
 *      num_qubits : const std::size_t
 *          Total number of qubits in the system
 *      num_trajectories : const unsigned int
 *          Total number of trajectories to simulate (must be > 0)
 *      thread_count : const unsigned int
 *          Total number of threads to distribute computation
 *      seed_offset : const unsigned int
 *          Added offset to each trajectory's seed value
 * 
 * Returns:
 *      None
 */
void monte_carlo_wavefunction_solver(const std::vector<ItemEntry>& instruction_list, complex128* __restrict__ state, const std::vector<noise_map>& single_qubit_instructions, const noise_map2q& two_qubit_instructions, const std::size_t num_qubits, cuint num_trajectories, cuint thread_count, cuint seed_offset){
    NoisePlan plan;
    build_noise_plan(instruction_list, single_qubit_instructions, two_qubit_instructions, plan);
    cuint group_size = fit_group_size(auto_group_size(num_qubits, thread_count), thread_count, num_trajectories);
    monte_carlo_wavefunction_grouped(instruction_list, plan.gate_functions, plan.noise_instructions, state, num_qubits, num_trajectories, thread_count, group_size, seed_offset);
}

/**
 * Main method to act as interface to simulate a given quantum circuit with/without noise
 * 
 * Inputs:
 *      instructions : py::list
 *          List of instruction tuples (gate_name, qubits, parameter) obtained from python; for "unitary" the third entry is the matrix,
 *          and the qubit list is reversed for the C++ kernels so that the first listed qubit is the most significant bit of the matrix
 *      statevector : py::array_t<complex128>
 *          Contiguous numpy array of dtype np.complex128 with 2^num_qubits zero entries, modified inplace. Afterwards it holds
 *          the final statevector (noise-free, return_state = true) or the probabilities in the real parts (noise-free with
 *          return_state = false, or the trajectory-averaged probabilities when noisy)
 *      single_qubit_noise_instructions : py::dict
 *          Dictionary of single qubit noise instructions obtained from python
 *      two_qubit_noise_instructions : py::dict
 *          Dictionary of two qubit noise instructions obtained from python
 *      num_qubits : std::size_t
 *          Total number of qubits in the system
 *      noisy : bool
 *          Flag that is used to determine whether to perform a noise-free or noise-aware simulation
 *      num_trajectories : const unsigned int
 *          Total number of trajectories to simulate when performing the noise-aware simulations (unused when noise-free)
 *      return_state : bool
 *          Flag used for pure statevector (noise-free) simulations to determine whether to return the state or its probabilities (ignored when noisy)
 *      thread_count : const unsigned int
 *          Total number of threads to distribute computation; capped at omp_get_max_threads() on the noise-free path only
 *      seed_offset : const unsigned int
 *          For noisy simulations only, additional offset value to each seed to use base_seed + offset + t
 * 
 * Returns:
 *      None
 */
void simulate_circuit(py::list instructions, py::array_t<complex128> statevector, py::dict single_qubit_noise_instructions, py::dict two_qubit_noise_instructions, std::size_t num_qubits, bool noisy, cuint num_trajectories, bool return_state, cuint thread_count, cuint seed_offset){
    std::vector<ItemEntry> instruction_list;
    instruction_list.reserve(py::len(instructions));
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
            for (std::size_t i = 0; i < dim; i++){
                #pragma GCC unroll 2
                for (std::size_t j = 0; j < dim; j++){
                    U[i][j] = a(i, j);
                }
            }
            entry.unitary_matrix = std::move(U);
            entry.params = -1.0;
            std::reverse(apply_to_qubits.begin(), apply_to_qubits.end());
            entry.qubits = std::move(apply_to_qubits);
        }
        else {
            entry.unitary_matrix = {};
            entry.qubits = std::move(apply_to_qubits);
            entry.params = item_tuple[2].cast<double>();
        }
        instruction_list.push_back(std::move(entry));
    }
    py::buffer_info state_info = statevector.request();
    auto * state = static_cast<complex128*>(state_info.ptr);
    if (noisy){
        std::vector<noise_map> single_qubit_instructions = parse_single_qubit_noise(single_qubit_noise_instructions);
        noise_map2q two_qubit_instructions = parse_two_qubit_noise(two_qubit_noise_instructions);
        monte_carlo_wavefunction_solver(instruction_list, state, single_qubit_instructions, two_qubit_instructions, num_qubits, num_trajectories, thread_count, seed_offset);
    }
    else {
        unsigned short max_usable_threads = std::min<unsigned short>(thread_count, static_cast<unsigned short>(omp_get_max_threads()));
        pure_state_solver(instruction_list, num_qubits, state, return_state, max_usable_threads);
    }
}

/**
 * Binder for syncing C++ code as a shared library to python.
 */
PYBIND11_MODULE(simulator, m){
    m.doc() = "Module for simulating quantum circuits with noise using the Monte Carlo Wavefunction method.";
    m.def("simulate_circuit", &simulate_circuit, "Simulates a quantum circuit with and without noise.", py::arg("instructions"), py::arg("statevector"), py::arg("single_qubit_noise_instructions"), py::arg("two_qubit_noise_instructions"), py::arg("num_qubits"), py::arg("noisy"), py::arg("num_trajectories"), py::arg("return_state"), py::arg("thread_count"), py::arg("seed_offset"));
}