/**
 * This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026
 * 
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.
 */

/**
 * This header file implements the execution of the MPI Monte-Carlo Wavefunction simulator (used by SimulatorMPI.cpp):
 * the circuit and noise model are broadcast from the root rank, the trajectories are split over the ranks, every rank runs its share with the
 * grouped trajectory loop of GroupTrajectories.hpp, and the per-rank sums are reduced and averaged on the root rank.
 */

#pragma once
#include "Communicator.hpp"
#include "TypeDefs.hpp"
#include "NoiseParser.hpp"
#include "GroupTrajectories.hpp"


/**
 * Function that sets the default number of OpenMP threads (omp_set_num_threads) for parallel regions without a num_threads clause
 *
 * Inputs:
 *      num_threads : const unsigned int
 *          Number of threads
 *
 * Returns:
 *      None
 */
void set_num_threads(cuint num_threads){
    omp_set_num_threads(num_threads);
}

/**
 * Function that runs this rank's share of the MCWF trajectories and returns the per-basis-state sum of their probabilities
 *
 * Inputs:
 *      instruction_list : std::list<ItemEntry>&
 *          Reference to the instructions of the circuit (not modified)
 *      single_qubit_instructions : std::vector<noise_map>&
 *          Reference to the single qubit noise instructions
 *      two_qubit_instructions : noise_map2q
 *          Two qubit noise instructions (copied)
 *      num_qubits : std::size_t
 *          Total number of qubits in the circuit
 *      trajectories_on_rank : int
 *          Number of trajectories to run on this rank (negative values count as 0)
 *      total_trajectories : int
 *          Total number of trajectories over all ranks
 *      num_threads : const unsigned int
 *          Number of OpenMP threads on this rank (also set as the OpenMP default via set_num_threads)
 *      rank : int
 *          Rank of this process
 *      size : int
 *          Number of ranks
 *
 * Returns:
 *      std::vector<double>
 *          Sum over this rank's trajectories of |psi_i|^2 for every basis index i (2^num_qubits entries, not averaged)
 *
 * Notes:
 *      With T = total_trajectories, the first trajectory index of this rank is rank * (T / size) + min(rank, T % size), matching distribute_trajectory.
 *      Trajectory t uses the seed 42 + t, so the ranks together use the seeds 42 .. 42 + T - 1, as the shared memory solver does.
 */
std::vector<double> run_trajectories_in_rank(std::list<ItemEntry>& instruction_list, std::vector<noise_map>& single_qubit_instructions, noise_map2q two_qubit_instructions, std::size_t num_qubits, int trajectories_on_rank, int total_trajectories, cuint num_threads, int rank, int size){
    set_num_threads(num_threads);
    const std::vector<ItemEntry> instructions(instruction_list.begin(), instruction_list.end());
    NoisePlan plan;
    build_noise_plan(instructions, single_qubit_instructions, two_qubit_instructions, plan);
    const int p = total_trajectories / size;
    const int q = total_trajectories % size;
    const unsigned offset = static_cast<unsigned>(rank * p + std::min(rank, q));
    const unsigned thread_count = std::max(1u, static_cast<unsigned>(num_threads));
    const unsigned trajectories = static_cast<unsigned>(std::max(trajectories_on_rank, 0));
    const unsigned group_size = fit_group_size(auto_group_size(num_qubits, thread_count), thread_count, trajectories);
    std::vector<double> local_sum(std::size_t{1} << num_qubits, 0.0);
    double* out = local_sum.data();
    run_grouped_trajectories(instructions, plan.gate_functions, plan.noise_instructions, num_qubits, trajectories, offset, thread_count, group_size, [out](const std::size_t i, const double sum){
        out[i] = sum;
    });
    return local_sum;
}


/**
 * Function that runs the MPI MCWF simulation on all ranks of comm (collective)
 *
 * Inputs:
 *      instruction_list : std::list<ItemEntry>&
 *          Instructions of the circuit; only read on root, replaced by root's instructions on every rank (broadcast_all)
 *      single_qubit_instructions : std::vector<noise_map>&
 *          Single qubit noise instructions; only read on root, replaced on every rank
 *      two_qubit_instructions : noise_map2q
 *          Two qubit noise instructions; only read on root
 *      num_qubits : std::size_t
 *          Total number of qubits in the circuit
 *      total_trajectories : int
 *          Total number of trajectories over all ranks (read on root)
 *      num_threads : const unsigned int
 *          Number of OpenMP threads per rank
 *      root : int
 *          Rank that holds the input and receives the result
 *      comm : MPI_Comm
 *          Communicator
 *
 * Returns:
 *      std::vector<double>
 *          On root: the trajectory-averaged probability of every basis state (2^num_qubits entries). On the other ranks: an empty vector
 *
 * Throws:
 *      std::invalid_argument
 *          - The circuit is empty after the broadcast (on every rank)
 *          - A gate is not supported (on every rank, from resolve_gate_functions)
 *      std::runtime_error
 *          - On root, from distribute_trajectory, if total_trajectories <= 0
 */
std::vector<double> execute(std::list<ItemEntry>& instruction_list, std::vector<noise_map>& single_qubit_instructions, noise_map2q two_qubit_instructions, std::size_t num_qubits, int total_trajectories, cuint num_threads, int root, MPI_Comm comm){
    int rank, num_ranks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &num_ranks);
    broadcast_all(instruction_list, single_qubit_instructions, two_qubit_instructions, root, comm);
    if (instruction_list.empty()){
        throw std::invalid_argument("Empty Circuit detected during execution.");
    }
    std::vector<int> trajectory_counts;
    if (rank == root){
        trajectory_counts = distribute_trajectory(total_trajectories, num_ranks);
    }
    int my_trajectories = scatter_trajectory_count(trajectory_counts, root, comm);
    std::vector<double> local_sum = run_trajectories_in_rank(instruction_list, single_qubit_instructions, two_qubit_instructions, num_qubits, my_trajectories, total_trajectories, num_threads, rank, num_ranks);
    std::vector<double> total_sum = reduce_final_result(local_sum, root, comm);
    if (rank == root && total_trajectories > 0){
        double divide_val = 1.0 / total_trajectories;
        #pragma omp parallel for shared(divide_val)
        for (std::size_t t = 0; t < total_sum.size(); ++t){
            total_sum[t] *= divide_val;
        }
    }
    return total_sum;
}