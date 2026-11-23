#pragma once
#include "Communicator.hpp"
#include "TypeDefs.hpp"
#include "NoiseParser.hpp"
#include "GroupTrajectories.hpp"


void set_num_threads(cuint num_threads){
    omp_set_num_threads(num_threads);
}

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