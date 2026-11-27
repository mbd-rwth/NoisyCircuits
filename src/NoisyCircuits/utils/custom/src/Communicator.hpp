/**
 * This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026
 * 
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.
 */

/**
 * This header file declares the MPI communication functions of the distributed memory simulator (SimulatorMPI.cpp, Executor.hpp):
 * broadcasting the circuit and noise model, splitting the trajectories over the ranks and reducing the results. Definitions are in Communicator.cpp.
 * The comments name parameters as in the definitions; where a declaration uses a different name, the comment says so.
 */

#pragma once
#include "TypeDefs.hpp"
#include <utility>
#include <mpi.h>
#include <cstddef>


// Communication API

// Broadcast the instructions and noise maps from root to all ranks of comm (collective); afterwards every rank holds root's data in the three arguments
void broadcast_all(std::list<ItemEntry>& instruction_list, std::vector<noise_map>& single_qubit_instructions, noise_map2q& two_qubit_instructions, int root, MPI_Comm comm);

// Scatter one trajectory count per rank from trajectory_counts (named trajectory_count here; only read on root) and return this rank's count (collective)
int scatter_trajectory_count(const std::vector<int>& trajectory_count, int root, MPI_Comm comm);

// Sum local_result (named rank_sum here) element-wise over all ranks onto root (collective); returns the sum on root and an empty vector on the other ranks
std::vector<double> reduce_final_result(const std::vector<double>& rank_sum, int root, MPI_Comm comm);

// Split total_trajectories over num_ranks ranks: every rank gets total_trajectories / num_ranks, the first total_trajectories % num_ranks ranks one more
std::vector<int> distribute_trajectory(int total_trajectories, int num_ranks);