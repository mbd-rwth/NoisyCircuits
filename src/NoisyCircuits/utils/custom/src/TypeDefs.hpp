/**
 * This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026
 * 
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.
 */

/**
 * This header file is responsible for library imports and custom data type definitions.
 */

#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <vector>
#include <complex>
#include <list>
#include <unordered_map>
#include <random>
#include <string>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstring>
#include <array>

namespace py = pybind11;

/**
 * Hash functor for std::pair<int, int> keys, used for the qubit pairs (q1, q2) in noise_map2q. Combines the hashes of both entries,
 * so (q1, q2) and (q2, q1) are different keys.
 */
struct pair_hash{
    std::size_t operator()(const std::pair<int, int>& p) const noexcept {
        std::size_t h1 = std::hash<int>{}(p.first);
        std::size_t h2 = std::hash<int>{}(p.second);
        return h1 ^ (h2 + 0x9e3779b9 + (h1 << 6) + (h1 >> 2));
    }
};

// Double precision complex number (one amplitude or matrix entry)
using complex128 = std::complex<double>;
// Read-only unsigned int, used for thread counts, trajectory counts and seeds (confusing name, to be renamed later)
using cuint = const unsigned int;
// Dense complex matrix stored as a vector of rows
using matrix = std::vector<std::vector<complex128>>;
// Dense real matrix stored as a vector of rows (measurement error matrices)
using real_matrix = std::vector<std::vector<double>>;
// Single qubit noise of one qubit: gate name -> Kraus operators (parse_single_qubit_noise returns one map per qubit)
using noise_map = std::unordered_map<std::string, std::vector<matrix>>;
// Two qubit noise: gate name -> qubit pair (q1, q2) -> Kraus operators
using noise_map2q = std::unordered_map<std::string, std::unordered_map<std::pair<int, int>, std::vector<matrix>, pair_hash>>;

/**
 * Struct that holds one instruction (gate) of the quantum circuit, as parsed from the python instruction list.
 */
struct ItemEntry{
    std::string gate_name;              // Name of the gate ("x", "rz", "cx", ..., "unitary")
    std::vector<std::size_t> qubits;    // Qubit indices; reversed for "unitary", so that qubits[b] belongs to bit b of the matrix index (first listed qubit = most significant bit)
    double params;                      // Gate parameter (angle), ignored by gates without a parameter; -1.0 for "unitary"
    matrix unitary_matrix;              // Matrix of a "unitary" instruction, empty for all other gates
};