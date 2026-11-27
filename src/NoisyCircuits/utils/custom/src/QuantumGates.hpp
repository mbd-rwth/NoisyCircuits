/**
 * This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026
 * 
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.
 */

/**
 * This header file consists of all necessary functions to apply quantum gates to a statevector. 
 * See the article: Díaz,  G. J., Steffenel,  L. A., Barrios,  C. J., & Couturier,  J. F. (2024). How to Build a Software Quantum Simulator. Preprints. https://doi.org/10.20944/preprints202409.1497.v1 for more information on the logic of applying local gate matrices to an entire statevector.
 */

#pragma once
#include "TypeDefs.hpp"

// Minimum number of independent loop items (amplitude pairs, quads or groups) before a loop runs in parallel; loops over single
// amplitudes use 2 * MIN_PARALLEL_GROUPS.
constexpr std::size_t MIN_PARALLEL_GROUPS = std::size_t{1} << 14;

// --------------------------------------------------------------------------------------------------------------------------------------
// Loop drivers for the single and two qubit gate kernels: they split the work among threads and vectorize runs of consecutive indices
// --------------------------------------------------------------------------------------------------------------------------------------

/**
 * Function that applies a kernel to every amplitude pair (i, i + stride) of the statevector, where i has the bit of the target qubit
 * (stride = 2^q) equal to 0. The dim / 2 pairs are split evenly into contiguous ranges among the threads (in parallel only if there are
 * at least MIN_PARALLEL_GROUPS pairs). For stride >= 4, runs of consecutive pairs map to consecutive indices and are vectorized.
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      dim : const std::size_t
 *          Length of the statevector
 *      stride : const std::size_t
 *          2^q for the target qubit q
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 *      kernel : Kernel
 *          Callable kernel(state, i, j) applied to every pair, with j = i + stride
 *
 * Returns:
 *      None
 */
template <typename Kernel>
static inline void for_each_pair(complex128* __restrict__ state, const std::size_t dim, const std::size_t stride, cuint thread_count, Kernel kernel){
    const std::size_t pairs = dim >> 1;
    #pragma omp parallel num_threads(thread_count) if(pairs >=  MIN_PARALLEL_GROUPS)
    {
        const std::size_t num_threads = omp_get_num_threads();
        const std::size_t thread_number = omp_get_thread_num();
        std::size_t p = pairs * thread_number / num_threads;
        const std::size_t end_pair = pairs * (thread_number + 1) / num_threads;
        if (stride >= 4){
            while (p < end_pair){
                const std::size_t end_run = std::min(end_pair, (p | (stride - 1)) + 1);
                const std::size_t i0 = (p & (stride - 1)) | ((p & ~(stride - 1)) << 1);
                const std::size_t length = end_run - p;
                #pragma omp simd
                for (std::size_t k = 0; k < length; ++k){
                    kernel(state, i0 + k, i0 + k + stride);
                }
                p = end_run;
            }
        }
        else {
            for (; p < end_pair; ++p){
                const std::size_t i = (p & (stride - 1)) | ((p & ~(stride - 1)) << 1);
                kernel(state, i, i + stride);
            }
        }
    }
}

/**
 * Function that applies a kernel to every group of four amplitudes (i, i + s1, i + s2, i + s1 + s2) of the statevector, where i has the
 * bits of both qubits equal to 0. The kernel receives only the base index i and addresses the four amplitudes itself. The dim / 4 groups
 * are split evenly into contiguous ranges among the threads (in parallel only if there are at least MIN_PARALLEL_GROUPS groups). If the
 * smaller stride is at least 4, runs of consecutive groups map to consecutive indices and are vectorized.
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      dim : const std::size_t
 *          Length of the statevector
 *      s1 : const std::size_t
 *          2^q1 for qubit q1
 *      s2 : const std::size_t
 *          2^q2 for qubit q2 (q2 != q1, in any order)
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 *      kernel : Kernel
 *          Callable kernel(state, i) applied to the base index i of every group
 *
 * Returns:
 *      None
 */
template <typename Kernel>
static inline void for_each_quad(complex128* __restrict__ state, const std::size_t dim, const std::size_t s1, const std::size_t s2, cuint thread_count, Kernel kernel){
    const std::size_t quads = dim >> 2;
    const std::size_t low = std::min(s1, s2);
    const std::size_t high = std::max(s1, s2);
    #pragma omp parallel num_threads(thread_count) if(quads >= MIN_PARALLEL_GROUPS)
    {
        const std::size_t num_threads = omp_get_num_threads();
        const std::size_t thread_number = omp_get_thread_num();
        std::size_t g = quads * thread_number / num_threads;
        const std::size_t end_g = quads * (thread_number + 1) / num_threads;
        if (low >= 4){
            while (g < end_g){
                const std::size_t end_run = std::min(end_g, (g | (low - 1)) + 1);
                const std::size_t g_low = (g & (low - 1)) | ((g & ~(low - 1)) << 1);
                const std::size_t i0 = (g_low & (high - 1)) | ((g_low & ~(high - 1)) << 1);
                const std::size_t length = end_run - g;
                # pragma omp simd
                for (std::size_t k = 0; k < length; ++k){
                    kernel(state, i0 + k);
                }
                g = end_run;
            }
        }
        else {
            for (; g < end_g; ++g){
                const std::size_t g_low = (g & (low - 1)) | ((g & ~(low - 1)) << 1);
                kernel(state, (g_low & (high - 1)) | ((g_low & ~(high - 1)) << 1));
            }
        }
    }
}

// --------------------------------------------------------------------------------------------------------------------------------------
// Code Section for Quantum Gate Application
// --------------------------------------------------------------------------------------------------------------------------------------

/**
 * Function that applies the X (NOT) Gate to the qubit q and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q : const std::size_t
 *          Qubit index to which to apply the gate
 *      q_null : const std::size_t
 *          Unused variable, kept for type signature consistency
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Unused variable, kept for type signature consistency
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_X_gate(complex128* __restrict__ state, const std::size_t q, const std::size_t q_null, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t stride = std::size_t{1} << q;
    for_each_pair(state, dim, stride, thread_count, [](complex128* __restrict__ s, const std::size_t i, const std::size_t j){
        const complex128 s0 = s[i];
        s[i] = s[j];
        s[j] = s0;
    });
}

/**
 * Function that applies the RZ Gate to the qubit q and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q : const std::size_t
 *          Qubit index to which to apply the gate
 *      q_null : const std::size_t
 *          Unused variable, kept for type signature consistency
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Angle of rotation
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_RZ_gate(complex128* __restrict__ state, const std::size_t q, const std::size_t q_null, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t stride = std::size_t{1} << q;
    const double cosine = std::cos(0.5 * theta);
    const double sine = std::sin(0.5 * theta);
    for_each_pair(state, dim, stride, thread_count, [cosine, sine](complex128* __restrict__ s, const std::size_t i, const std::size_t j){
        const double a = s[i].real(), b = s[i].imag(), c = s[j].real(), d = s[j].imag();
        s[i] = complex128(cosine * a + sine * b, cosine * b - sine * a);
        s[j] = complex128(cosine * c - sine * d, cosine * d + sine * c);
    });
}

/**
 * Function that applies the RX Gate to the qubit q and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q : const std::size_t
 *          Qubit index to which to apply the gate
 *      q_null : const std::size_t
 *          Unused variable, kept for type signature consistency
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Angle of rotation
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_RX_gate(complex128* __restrict__ state, const std::size_t q, const std::size_t q_null, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t stride = std::size_t{1} << q;
    const double cosine = std::cos(0.5 * theta);
    const double sine = std::sin(0.5 * theta);
    for_each_pair(state, dim, stride, thread_count, [cosine, sine](complex128* __restrict__ s, const std::size_t i, const std::size_t j){
        const double a = s[i].real(), b = s[i].imag(), c = s[j].real(), d = s[j].imag();
        s[i] = complex128(cosine * a + sine * d, cosine * b - sine * c);
        s[j] = complex128(sine * b + cosine * c, cosine * d - sine * a);
    });
}

/**
 * Function that applies the SX Gate to the qubit q and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q : const std::size_t
 *          Qubit index to which to apply the gate
 *      q_null : const std::size_t
 *          Unused variable, kept for type signature consistency
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Unused variable, kept for type signature consistency
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_SX_gate(complex128* __restrict__ state, const std::size_t q, const std::size_t q_null, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t stride = std::size_t{1} << q;
    for_each_pair(state, dim, stride, thread_count, [](complex128* __restrict__ s, const std::size_t i, const std::size_t j){
        const double a = s[i].real(), b = s[i].imag(), c = s[j].real(), d = s[j].imag();
        s[i] = complex128(0.5 * (a - b + c + d), 0.5 * (a + b - c + d));
        s[j] = complex128(0.5 * (a + b + c - d), 0.5 * (-a + b + c + d));
    });
}

/**
 * Function that applies the RY Gate to the qubit q and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q : const std::size_t
 *          Qubit index to which to apply the gate
 *      q_null : const std::size_t
 *          Unused variable, kept for type signature consistency
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Angle of rotation
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_RY_gate(complex128* __restrict__ state, const std::size_t q, const std::size_t q_null, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t stride = std::size_t{1} << q;
    const double cosine = std::cos(0.5 * theta);
    const double sine = std::sin(0.5 * theta);
    for_each_pair(state, dim, stride, thread_count, [cosine, sine](complex128* __restrict__ s, const std::size_t i, const std::size_t j){
        const double a = s[i].real(), b = s[i].imag(), c = s[j].real(), d = s[j].imag();
        s[i] = complex128(cosine * a - sine * c, cosine * b - sine * d);
        s[j] = complex128(sine * a + cosine * c, sine * b + cosine * d);
    });
}

/**
 * Function that applies the Hadamard Gate to the qubit q and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q : const std::size_t
 *          Qubit index to which to apply the gate
 *      q_null : const std::size_t
 *          Unused variable, kept for type signature consistency
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Unused variable, kept for type signature consistency
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_H_gate(complex128* __restrict__ state, const std::size_t q, const std::size_t q_null, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t stride = std::size_t{1} << q;
    constexpr double inv_sqrt_2 = 0.7071067811865475;
    for_each_pair(state, dim, stride, thread_count, [](complex128* __restrict__ s, const std::size_t i, const std::size_t j){
        const double a = s[i].real(), b = s[i].imag(), c = s[j].real(), d = s[j].imag();
        s[i] = complex128(inv_sqrt_2 * (a + c), inv_sqrt_2 * (b + d));
        s[j] = complex128(inv_sqrt_2 * (a - c), inv_sqrt_2 * (b - d));
    });
}

/**
 * Function that applies the Phase Gate to the qubit q and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q : const std::size_t
 *          Qubit index to which to apply the gate
 *      q_null : const std::size_t
 *          Unused variable, kept for type signature consistency
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Phase Shift angle
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_P_gate(complex128* __restrict__ state, const std::size_t q, const std::size_t q_null, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t stride = std::size_t{1} << q;
    const double cosine = std::cos(theta);
    const double sine = std::sin(theta);
    for_each_pair(state, dim, stride, thread_count, [cosine, sine](complex128* __restrict__ s, const std::size_t i, const std::size_t j){
        const double c = s[j].real(), d = s[j].imag();
        s[j] = complex128(c * cosine - d * sine, c * sine + d * cosine);
    });
}

/**
 * Function that applies the CZ Gate to the qubit q2 with qubit q1 as the control and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q1 : const std::size_t
 *          Control Qubit
 *      q2 : const std::size_t
 *          Target Qubit
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Unused variable, kept for type signature consistency
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_CZ_gate(complex128* __restrict__ state, const std::size_t q1, const std::size_t q2, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t s1 = std::size_t{1} << q1;
    const std::size_t s2 = std::size_t{1} << q2;
    const std::size_t s11 = s1 + s2;
    for_each_quad(state, dim, s1, s2, thread_count, [s11](complex128* __restrict__ s, const std::size_t i){
        s[i + s11] = -s[i + s11];
    });
}

/**
 * Function that applies the RZZ Gate to the qubits q1 and q2, and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q1 : const std::size_t
 *          Qubit Index 1
 *      q2 : const std::size_t
 *          Qubit Index 2
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Angle of rotation
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_RZZ_gate(complex128* __restrict__ state, const std::size_t q1, const std::size_t q2, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t sq1 = std::size_t{1} << q1;
    const std::size_t sq2 = std::size_t{1} << q2;
    const double cosine = std::cos(0.5 * theta);
    const double sine = std::sin(0.5 * theta);
    for_each_quad(state, dim, sq1, sq2, thread_count, [sq1, sq2, cosine, sine](complex128* __restrict__ s, const std::size_t i){
        const std::size_t idx[4] = {i, i + sq1, i + sq2, i + sq1 + sq2};
        const double sign[4] = {1.0, -1.0, -1.0, 1.0};
        for (int k = 0; k < 4; ++k){
            const double a = s[idx[k]].real(), b = s[idx[k]].imag();
            s[idx[k]] = complex128(cosine * a + sign[k] * sine * b, cosine * b - sign[k] * sine * a);
        }
    });
}

/**
 * Function that applies the ECR Gate to the qubit q2 with qubit q1 as the control and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q1 : const std::size_t
 *          Control Qubit
 *      q2 : const std::size_t
 *          Target Qubit
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Unused variable, kept for type signature consistency
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_ECR_gate(complex128* __restrict__ state, const std::size_t q1, const std::size_t q2, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t sq1 = std::size_t{1} << q1;
    const std::size_t sq2 = std::size_t{1} << q2;
    constexpr double r = 0.7071067811865475;
    for_each_quad(state, dim, sq1, sq2, thread_count, [sq1, sq2](complex128* __restrict__ s, const std::size_t i){
        const std::size_t i01 = i + sq1, i10 = i + sq2, i11 = i + sq1 + sq2;
        const double a00 = s[i].real(), b00 = s[i].imag(), a01 = s[i01].real(), b01 = s[i01].imag();
        const double a10 = s[i10].real(), b10 = s[i10].imag(), a11 = s[i11].real(), b11 = s[i11].imag();
        s[i] = complex128(r * (a01 - b11), r * (b01 + a11));
        s[i01] = complex128(r * (a00 + b10), r * (b00 - a10));
        s[i10] = complex128(r * (a11 - b01), r * (b11 + a01));
        s[i11] = complex128(r * (a10 + b00), r * (b10 - a00));
    });
}

/**
 * Function that applies the CX Gate to the qubit q2 with qubit q1 as the control and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q1 : const std::size_t
 *          Control Qubit
 *      q2 : const std::size_t
 *          Target Qubit
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Unused variable, kept for type signature consistency
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_CX_gate(complex128* __restrict__ state, const std::size_t q1, const std::size_t q2, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t sq1 = std::size_t{1} << q1;
    const std::size_t sq2 = std::size_t{1} << q2;
    for_each_quad(state, dim, sq1, sq2, thread_count, [sq1, sq2](complex128* __restrict__ s, const std::size_t i){
        const complex128 s01 = s[i + sq1];
        s[i + sq1] = s[i + sq1 + sq2];
        s[i + sq1 + sq2] = s01;
    });
}

/**
 * Function that applies the SWAP Gate to qubits q1 and q2 and modifies the state vector inplace
 * 
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      q1 : const std::size_t
 *          Qubit Index 1
 *      q2 : const std::size_t
 *          Qubit Index 2
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Unused variable, kept for type signature consistency
 *      U : const matrix&
 *          Unused variable, kept for type signature consistency
 *      target_qubits : const std::vector<std::size_t>& 
 *          Unused variable, kept for type signature consistency
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 * 
 * Returns:
 *      None
 */
static inline void apply_SWAP_gate(complex128* __restrict__ state, const std::size_t q1, const std::size_t q2, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t sq1 = std::size_t{1} << q1;
    const std::size_t sq2 = std::size_t{1} << q2;
    for_each_quad(state, dim, sq1, sq2, thread_count, [sq1, sq2](complex128* __restrict__ s, const std::size_t i){
        const complex128 s01 = s[i + sq1];
        s[i + sq1] = s[i + sq2];
        s[i + sq2] = s01;
    });
}

// --------------------------------------------------------------------------------------------------------------------------------------
// Code Section for Applying Arbitrary Quantum Unitary Gates
// --------------------------------------------------------------------------------------------------------------------------------------
//
// An arbitrary unitary is classified with exact (==) tests on its entries and applied with the cheapest kernel that computes the same
// matrix-vector product (apply_unitary_gate):
//   * diagonal     -> phases only (apply_diagonal_matrix), which also covers the identity (nothing is done) and a global phase. Bits the
//                     phases do not depend on are skipped, and bits on which all phases != 1 agree act as controls, so P, CP, CZ, CCZ, ...
//                     only touch the amplitudes whose phase changes
//   * controlled   -> searched only for at most MAX_CONTROL_SEARCH_QUBITS targets: bits on which the unitary does not mix the two values and
//                     acts as the identity for one value are controls. They are exploited only when at most 2 targets remain; the gate then
//                     acts only on the selected subspace (CX, CCX, CRX, CSWAP, controlled 2-qubit gates, ...)
//   * exchange     -> X on 1 remaining target or SWAP on 2 remaining targets, with or without controls, exchange amplitudes without
//                     arithmetic
//   * otherwise    -> dense application on the 1 or 2 remaining targets (with or without controls), or of the full matrix on 3, 4 or more
//                     targets (controls found there are not exploited)
// Bit b of a row/column index of U belongs to target_qubits[b].

// Largest number of target qubits for which control qubits are searched (cost O(k^2 4^k) per call)
constexpr std::size_t MAX_CONTROL_SEARCH_QUBITS = 6;

/**
 * Function that inserts a zero bit at each of the bit positions in sorted_targets, from the lowest to the highest. The positions refer to
 * the result, so they must be given in ascending order. Maps a group index to the first amplitude index of the group.
 *
 * Inputs:
 *      index : std::size_t
 *          Index into which the zero bits are inserted
 *      sorted_targets : const std::size_t*
 *          Pointer to the bit positions at which to insert the zero bits, given in ascending order
 *      num_qubits : const std::size_t
 *          Number of bit positions in sorted_targets (number of inserted zero bits)
 *
 * Returns:
 *      std::size_t
 *          Index with a zero bit at every position in the sorted targets
 */
static inline std::size_t insert_zero_bits(std::size_t index, const std::size_t* sorted_targets, const std::size_t num_qubits){
    for (std::size_t i = 0; i < num_qubits; ++i){
        const std::size_t low = (std::size_t{1} << sorted_targets[i]) - 1;
        index = (index & low) | ((index & ~low) << 1);
    }
    return index;
}

/**
 * Function that applies a kernel to every amplitude index whose bits at the fixed positions equal a given pattern (one index per group,
 * dim / 2^num_fixed groups). The groups are split evenly into contiguous ranges among the threads (in parallel only if there are at least
 * MIN_PARALLEL_GROUPS groups). If the lowest fixed bit position is at least 2, consecutive groups map to consecutive indices in runs of
 * 2^(lowest fixed bit position), which are vectorized. If it is 0 or 1, consecutive groups map to single (position 0) or paired
 * (position 1) indices with a constant stride over the lowest block of adjacent fixed bits, and these strided runs are vectorized.
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      dim : const std::size_t
 *          Length of the statevector
 *      sorted_fixed : const std::size_t*
 *          Pointer to the fixed bit positions in ascending order (at least one)
 *      num_fixed : const std::size_t
 *          Number of fixed bit positions
 *      pattern : const std::size_t
 *          Values of the fixed bits (set only at fixed positions)
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 *      kernel : Kernel
 *          Callable kernel(state, i) applied to the index i of every group
 *
 * Returns:
 *      None
 */
template <typename Kernel>
static inline void for_each_group(complex128* __restrict__ state, const std::size_t dim, const std::size_t* sorted_fixed, const std::size_t num_fixed, const std::size_t pattern, cuint thread_count, Kernel kernel){
    const std::size_t groups = dim >> num_fixed;
    const std::size_t low_bit = sorted_fixed[0];
    const std::size_t low = std::size_t{1} << low_bit;
    #pragma omp parallel num_threads(thread_count) if(groups >= MIN_PARALLEL_GROUPS)
    {
        const std::size_t num_threads = omp_get_num_threads();
        const std::size_t thread_number = omp_get_thread_num();
        std::size_t g = groups * thread_number / num_threads;
        const std::size_t end_g = groups * (thread_number + 1) / num_threads;
        if (low >= 4){
            while (g < end_g){
                const std::size_t end_run = std::min(end_g, (g | (low - 1)) + 1);
                const std::size_t i0 = insert_zero_bits(g, sorted_fixed, num_fixed) | pattern;
                const std::size_t length = end_run - g;
                #pragma omp simd
                for (std::size_t k = 0; k < length; ++k){
                    kernel(state, i0 + k);
                }
                g = end_run;
            }
        }
        else {
            // Lowest fixed bit is 0 or 1: consecutive groups step over the lowest block of fixed bits with a constant stride
            std::size_t contiguous = 1;
            while (contiguous < num_fixed && sorted_fixed[contiguous] == low_bit + contiguous){
                ++contiguous;
            }
            const std::size_t stride = std::size_t{1} << (low_bit + contiguous);
            const std::size_t run = contiguous < num_fixed ? std::size_t{1} << (sorted_fixed[contiguous] - contiguous) : groups;
            while (g < end_g){
                const std::size_t run_start = g & ~(run - 1);
                const std::size_t end_run = std::min(end_g, run_start + run);
                const std::size_t i0 = insert_zero_bits(run_start, sorted_fixed, num_fixed) | pattern;
                if (low_bit == 0){
                    #pragma omp simd
                    for (std::size_t x = g - run_start; x < end_run - run_start; ++x){
                        kernel(state, i0 + x * stride);
                    }
                }
                else {
                    #pragma omp simd
                    for (std::size_t x = g - run_start; x < end_run - run_start; ++x){
                        kernel(state, i0 + (x >> 1) * stride + (x & 1));
                    }
                }
                g = end_run;
            }
        }
    }
}

/**
 * Function that multiplies the whole statevector by a phase
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      dim : const std::size_t
 *          Length of the statevector
 *      phase : const complex128
 *          Phase factor
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 *
 * Returns:
 *      None
 */
static inline void scale_state(complex128* __restrict__ state, const std::size_t dim, const complex128 phase, cuint thread_count){
    const double phase_real = phase.real(), phase_imag = phase.imag();
    #pragma omp parallel for simd schedule(static) num_threads(thread_count) if(dim >= (MIN_PARALLEL_GROUPS << 1))
    for (std::size_t i = 0; i < dim; ++i){
        const double a = state[i].real(), b = state[i].imag();
        state[i] = complex128(phase_real * a - phase_imag * b, phase_real * b + phase_imag * a);
    }
}

/**
 * Function that applies a diagonal unitary matrix to a given state inplace. Target bits the phases do not depend on are skipped; if the
 * phases do not depend on any bit, the state is multiplied by the common phase (nothing is done for the identity). Bits on which all
 * phases != 1 agree act as controls, so only the amplitudes of that control subspace are visited, and each of them is multiplied by its
 * phase (which can still be 1 for some of them).
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector of the system
 *      dim : const std::size_t
 *          Length of the statevector
 *      U : const matrix&
 *          Reference to the diagonal unitary matrix (only the diagonal is read), bit b of its index belongs to target_qubits[b]
 *      target_qubits : const std::vector<std::size_t>&
 *          Reference to the vector containing the indices of the target qubits
 *      thread_count : const unsigned int
 *          Number of threads to use for parallelization
 *
 * Returns:
 *      None
 */
static inline void apply_diagonal_matrix(complex128* __restrict__ state, const std::size_t dim, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t num_targets = target_qubits.size();
    const std::size_t inner_dim = std::size_t{1} << num_targets;
    const complex128 one(1.0, 0.0);

    // Local bits on which the phase depends
    std::size_t relevant = 0;
    for (std::size_t b = 0; b < num_targets; ++b){
        const std::size_t m = std::size_t{1} << b;
        for (std::size_t l = 0; l < inner_dim; ++l){
            if (!(l & m) && U[l][l] != U[l | m][l | m]){
                relevant |= m;
                break;
            }
        }
    }
    // All phases equal: identity or global phase
    if (relevant == 0){
        if (U[0][0] != one){
            scale_state(state, dim, U[0][0], thread_count);
        }
        return;
    }

    // Relevant bits on which all phases != 1 agree act as controls; the others are free
    std::size_t common_ones = inner_dim - 1, any_ones = 0;
    for (std::size_t l = 0; l < inner_dim; ++l){
        if (U[l][l] != one){
            common_ones &= l;
            any_ones |= l;
        }
    }
    const std::size_t control_ones = common_ones & relevant;
    const std::size_t control_bits = (control_ones | (~any_ones & (inner_dim - 1))) & relevant;
    const std::size_t free_bits = relevant & ~control_bits;

    std::size_t sorted_fixed[64], free_local[64], free_offsets[64];
    std::size_t num_fixed = 0, num_free = 0, pattern = 0;
    for (std::size_t b = 0; b < num_targets; ++b){
        const std::size_t m = std::size_t{1} << b;
        if (!(relevant & m)){
            continue;
        }
        sorted_fixed[num_fixed++] = target_qubits[b];
        if (control_ones & m){
            pattern |= std::size_t{1} << target_qubits[b];
        }
        if (free_bits & m){
            free_local[num_free] = m;
            free_offsets[num_free] = std::size_t{1} << target_qubits[b];
            ++num_free;
        }
    }
    std::sort(sorted_fixed, sorted_fixed + num_fixed);
    // Phase of the amplitude with the free bits x (the bits the phase does not depend on are taken as 0)
    auto phase_of = [&](const std::size_t x) -> complex128 {
        std::size_t l = control_ones;
        for (std::size_t j = 0; j < num_free; ++j){
            if ((x >> j) & 1) l |= free_local[j];
        }
        return U[l][l];
    };

    if (num_free == 0){
        const complex128 p = phase_of(0);
        const double pr = p.real(), pi = p.imag();
        for_each_group(state, dim, sorted_fixed, num_fixed, pattern, thread_count, [pr, pi](complex128* __restrict__ s, const std::size_t i){
            const double a = s[i].real(), b = s[i].imag();
            s[i] = complex128(pr * a - pi * b, pr * b + pi * a);
        });
    }
    else if (num_free == 1){
        const complex128 p0 = phase_of(0), p1 = phase_of(1);
        const double p0r = p0.real(), p0i = p0.imag(), p1r = p1.real(), p1i = p1.imag();
        const std::size_t o = free_offsets[0];
        for_each_group(state, dim, sorted_fixed, num_fixed, pattern, thread_count, [=](complex128* __restrict__ s, const std::size_t i){
            const double a = s[i].real(), b = s[i].imag(), c = s[i + o].real(), d = s[i + o].imag();
            s[i] = complex128(p0r * a - p0i * b, p0r * b + p0i * a);
            s[i + o] = complex128(p1r * c - p1i * d, p1r * d + p1i * c);
        });
    }
    else if (num_free == 2){
        const complex128 p0 = phase_of(0), p1 = phase_of(1), p2 = phase_of(2), p3 = phase_of(3);
        const double p0r = p0.real(), p0i = p0.imag(), p1r = p1.real(), p1i = p1.imag();
        const double p2r = p2.real(), p2i = p2.imag(), p3r = p3.real(), p3i = p3.imag();
        const std::size_t o1 = free_offsets[0], o2 = free_offsets[1], o3 = free_offsets[0] + free_offsets[1];
        for_each_group(state, dim, sorted_fixed, num_fixed, pattern, thread_count, [=](complex128* __restrict__ s, const std::size_t i){
            const double a0 = s[i].real(), b0 = s[i].imag(), a1 = s[i + o1].real(), b1 = s[i + o1].imag();
            const double a2 = s[i + o2].real(), b2 = s[i + o2].imag(), a3 = s[i + o3].real(), b3 = s[i + o3].imag();
            s[i] = complex128(p0r * a0 - p0i * b0, p0r * b0 + p0i * a0);
            s[i + o1] = complex128(p1r * a1 - p1i * b1, p1r * b1 + p1i * a1);
            s[i + o2] = complex128(p2r * a2 - p2i * b2, p2r * b2 + p2i * a2);
            s[i + o3] = complex128(p3r * a3 - p3i * b3, p3r * b3 + p3i * a3);
        });
    }
    else {
        const std::size_t num_phases = std::size_t{1} << num_free;
        std::vector<double> phase_real(num_phases), phase_imag(num_phases);
        std::vector<std::size_t> offsets(num_phases, 0);
        for (std::size_t x = 0; x < num_phases; ++x){
            const complex128 p = phase_of(x);
            phase_real[x] = p.real();
            phase_imag[x] = p.imag();
            for (std::size_t j = 0; j < num_free; ++j){
                if ((x >> j) & 1) offsets[x] |= free_offsets[j];
            }
        }
        const double* __restrict__ pr = phase_real.data();
        const double* __restrict__ pi = phase_imag.data();
        const std::size_t* __restrict__ off = offsets.data();
        for_each_group(state, dim, sorted_fixed, num_fixed, pattern, thread_count, [=](complex128* __restrict__ s, const std::size_t i){
            for (std::size_t x = 0; x < num_phases; ++x){
                const std::size_t j = i + off[x];
                const double a = s[j].real(), b = s[j].imag();
                s[j] = complex128(pr[x] * a - pi[x] * b, pr[x] * b + pi[x] * a);
            }
        });
    }
}

/**
 * Coefficients of a dense 4x4 matrix as separate scalars, so that the 2 qubit kernels vectorize over consecutive groups
 */
struct DenseQuadCoefficients{
    double r00, i00, r01, i01, r02, i02, r03, i03;
    double r10, i10, r11, i11, r12, i12, r13, i13;
    double r20, i20, r21, i21, r22, i22, r23, i23;
    double r30, i30, r31, i31, r32, i32, r33, i33;
};

/**
 * Function that applies a dense 4x4 matrix to T consecutive groups starting at p. Real and imaginary parts are split into tiles, so the
 * products vectorize over the groups without shuffles.
 * 
 * Template parameters:
 *      T : std::size_t
 *          Number of consecutive groups in the tile (apply_dense_quad uses 8 and 4)
 * 
 * Inputs:
 *      p : complex128*
 *          Pointer to the first amplitude of the first group
 *      offsets : const std::size_t*
 *          Offsets (0, o1, o2, o1 + o2) of the four amplitudes of a group
 *      ur : const double*
 *          Real parts of the matrix in row-major order
 *      ui : const double*
 *          Imaginary parts of the matrix in row-major order
 * 
 * Returns:
 *      None
 */
template <std::size_t T>
static inline void apply_dense_quad_tile(complex128* __restrict__ p, const std::size_t* offsets, const double* ur, const double* ui){
    double xr[4][T], xi[4][T];
    for (std::size_t c = 0; c < 4; ++c){
        #pragma omp simd
        for (std::size_t k = 0; k < T; ++k){
            xr[c][k] = p[offsets[c] + k].real();
            xi[c][k] = p[offsets[c] + k].imag();
        }
    }
    for (std::size_t r = 0; r < 4; ++r){
        double yr[T], yi[T];
        #pragma omp simd
        for (std::size_t k = 0; k < T; ++k){
            yr[k] = ur[4 * r] * xr[0][k] - ui[4 * r] * xi[0][k];
            yi[k] = ur[4 * r] * xi[0][k] + ui[4 * r] * xr[0][k];
        }
        for (std::size_t c = 1; c < 4; ++c){
            #pragma omp simd
            for (std::size_t k = 0; k < T; ++k){
                yr[k] += ur[4 * r + c] * xr[c][k] - ui[4 * r + c] * xi[c][k];
                yi[k] += ur[4 * r + c] * xi[c][k] + ui[4 * r + c] * xr[c][k];
            }
        }
        #pragma omp simd
        for (std::size_t k = 0; k < T; ++k){
            p[offsets[r] + k] = complex128(yr[k], yi[k]);
        }
    }
}

/**
 * Function that applies a dense 4x4 matrix V on the amplitudes (i, i + o1, i + o2, i + o1 + o2) of every group
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      dim : const std::size_t
 *          Length of the statevector
 *      V : const complex128*
 *          Pointer to the 4x4 matrix in row-major order (bit 0 of the index belongs to o1, bit 1 to o2)
 *      o1 : const std::size_t
 *          Stride of the target qubit of bit 0 of the matrix index
 *      o2 : const std::size_t
 *          Stride of the target qubit of bit 1 of the matrix index
 *      sorted_fixed : const std::size_t*
 *          Pointer to the fixed bit positions (targets and controls) in ascending order
 *      num_fixed : const std::size_t
 *          Number of fixed bit positions
 *      pattern : const std::size_t
 *          Values of the control bits
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 *
 * Returns:
 *      None
 */
static inline void apply_dense_quad(complex128* __restrict__ state, const std::size_t dim, const complex128* V, const std::size_t o1, const std::size_t o2, const std::size_t* sorted_fixed, const std::size_t num_fixed, const std::size_t pattern, cuint thread_count){
    const DenseQuadCoefficients u{
        V[0].real(), V[0].imag(), V[1].real(), V[1].imag(), V[2].real(), V[2].imag(), V[3].real(), V[3].imag(),
        V[4].real(), V[4].imag(), V[5].real(), V[5].imag(), V[6].real(), V[6].imag(), V[7].real(), V[7].imag(),
        V[8].real(), V[8].imag(), V[9].real(), V[9].imag(), V[10].real(), V[10].imag(), V[11].real(), V[11].imag(),
        V[12].real(), V[12].imag(), V[13].real(), V[13].imag(), V[14].real(), V[14].imag(), V[15].real(), V[15].imag()};
    const std::size_t o3 = o1 + o2;
    auto kernel = [u, o1, o2, o3](complex128* __restrict__ s, const std::size_t i) __attribute__((always_inline)) {
        const double a0 = s[i].real(), b0 = s[i].imag(), a1 = s[i + o1].real(), b1 = s[i + o1].imag();
        const double a2 = s[i + o2].real(), b2 = s[i + o2].imag(), a3 = s[i + o3].real(), b3 = s[i + o3].imag();
        s[i] = complex128((u.r00 * a0 - u.i00 * b0) + (u.r01 * a1 - u.i01 * b1) + (u.r02 * a2 - u.i02 * b2) + (u.r03 * a3 - u.i03 * b3),
                          (u.r00 * b0 + u.i00 * a0) + (u.r01 * b1 + u.i01 * a1) + (u.r02 * b2 + u.i02 * a2) + (u.r03 * b3 + u.i03 * a3));
        s[i + o1] = complex128((u.r10 * a0 - u.i10 * b0) + (u.r11 * a1 - u.i11 * b1) + (u.r12 * a2 - u.i12 * b2) + (u.r13 * a3 - u.i13 * b3),
                               (u.r10 * b0 + u.i10 * a0) + (u.r11 * b1 + u.i11 * a1) + (u.r12 * b2 + u.i12 * a2) + (u.r13 * b3 + u.i13 * a3));
        s[i + o2] = complex128((u.r20 * a0 - u.i20 * b0) + (u.r21 * a1 - u.i21 * b1) + (u.r22 * a2 - u.i22 * b2) + (u.r23 * a3 - u.i23 * b3),
                               (u.r20 * b0 + u.i20 * a0) + (u.r21 * b1 + u.i21 * a1) + (u.r22 * b2 + u.i22 * a2) + (u.r23 * b3 + u.i23 * a3));
        s[i + o3] = complex128((u.r30 * a0 - u.i30 * b0) + (u.r31 * a1 - u.i31 * b1) + (u.r32 * a2 - u.i32 * b2) + (u.r33 * a3 - u.i33 * b3),
                               (u.r30 * b0 + u.i30 * a0) + (u.r31 * b1 + u.i31 * a1) + (u.r32 * b2 + u.i32 * a2) + (u.r33 * b3 + u.i33 * a3));
    };
    if (sorted_fixed[0] < 2){
        for_each_group(state, dim, sorted_fixed, num_fixed, pattern, thread_count, kernel);
        return;
    }
    // Runs of at least 4 consecutive groups are applied in tiles of 4 or 8 groups
    double ur[16], ui[16];
    for (std::size_t e = 0; e < 16; ++e){
        ur[e] = V[e].real();
        ui[e] = V[e].imag();
    }
    const std::size_t groups = dim >> num_fixed;
    const std::size_t low = std::size_t{1} << sorted_fixed[0];
    #pragma omp parallel num_threads(thread_count) if(groups >= MIN_PARALLEL_GROUPS)
    {
        const std::size_t num_threads = omp_get_num_threads();
        const std::size_t thread_number = omp_get_thread_num();
        std::size_t g = groups * thread_number / num_threads;
        const std::size_t end_g = groups * (thread_number + 1) / num_threads;
        const std::size_t offsets[4] = {0, o1, o2, o3};
        while (g < end_g){
            const std::size_t end_run = std::min(end_g, (g | (low - 1)) + 1);
            const std::size_t i0 = insert_zero_bits(g, sorted_fixed, num_fixed) | pattern;
            const std::size_t length = end_run - g;
            std::size_t t = 0;
            for (; t + 8 <= length; t += 8){
                apply_dense_quad_tile<8>(state + i0 + t, offsets, ur, ui);
            }
            for (; t + 4 <= length; t += 4){
                apply_dense_quad_tile<4>(state + i0 + t, offsets, ur, ui);
            }
            for (; t < length; ++t){
                kernel(state, i0 + t);
            }
            g = end_run;
        }
    }
}

/**
 * Function that applies a dense 2x2 matrix V on the amplitudes (i, i + o) of every group
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      dim : const std::size_t
 *          Length of the statevector
 *      V : const complex128*
 *          Pointer to the 2x2 matrix in row-major order
 *      o : const std::size_t
 *          Stride of the target qubit
 *      sorted_fixed : const std::size_t*
 *          Pointer to the fixed bit positions (target and controls) in ascending order
 *      num_fixed : const std::size_t
 *          Number of fixed bit positions
 *      pattern : const std::size_t
 *          Values of the control bits
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 *
 * Returns:
 *      None
 */
static inline void apply_dense_pair(complex128* __restrict__ state, const std::size_t dim, const complex128* V, const std::size_t o, const std::size_t* sorted_fixed, const std::size_t num_fixed, const std::size_t pattern, cuint thread_count){
    const double u00_real = V[0].real(), u01_real = V[1].real(), u10_real = V[2].real(), u11_real = V[3].real();
    const double u00_imag = V[0].imag(), u01_imag = V[1].imag(), u10_imag = V[2].imag(), u11_imag = V[3].imag();
    for_each_group(state, dim, sorted_fixed, num_fixed, pattern, thread_count, [=](complex128* __restrict__ s, const std::size_t i){
        const std::size_t j = i + o;
        const double a = s[i].real(), b = s[i].imag(), c = s[j].real(), d = s[j].imag();
        s[i] = complex128(u00_real * a - u00_imag * b + u01_real * c - u01_imag * d, u00_real * b + u00_imag * a + u01_real * d + u01_imag * c);
        s[j] = complex128(u10_real * a - u10_imag * b + u11_real * c - u11_imag * d, u10_real * b + u10_imag * a + u11_real * d + u11_imag * c);
    });
}

/**
 * Function that exchanges the amplitudes i + o1 and i + o2 of every group (X gate for o1 = 0, SWAP gate for two target strides)
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      dim : const std::size_t
 *          Length of the statevector
 *      o1 : const std::size_t
 *          Offset of the first exchanged amplitude within a group (0 for X, stride of the first target for SWAP)
 *      o2 : const std::size_t
 *          Offset of the second exchanged amplitude within a group (stride of the target for X, of the second target for SWAP)
 *      sorted_fixed : const std::size_t*
 *          Pointer to the fixed bit positions (targets and controls) in ascending order
 *      num_fixed : const std::size_t
 *          Number of fixed bit positions
 *      pattern : const std::size_t
 *          Values of the control bits
 *      thread_count : const unsigned int
 *          Number of threads to distribute the computation
 *
 * Returns:
 *      None
 */
static inline void apply_exchange(complex128* __restrict__ state, const std::size_t dim, const std::size_t o1, const std::size_t o2, const std::size_t* sorted_fixed, const std::size_t num_fixed, const std::size_t pattern, cuint thread_count){
    for_each_group(state, dim, sorted_fixed, num_fixed, pattern, thread_count, [o1, o2](complex128* __restrict__ s, const std::size_t i){
        const complex128 t = s[i + o1];
        s[i + o1] = s[i + o2];
        s[i + o2] = t;
    });
}

/**
 * Function that checks whether local bit m (as a mask) of a D x D matrix is a control bit with the given value, i.e. the matrix does not
 * mix the two values of the bit and acts as the identity where the bit differs from the value
 *
 * Inputs:
 *      V : const std::vector<complex128>&
 *          Reference to the matrix in row-major order
 *      D : const std::size_t
 *          Dimension of the matrix
 *      m : const std::size_t
 *          Mask of the local bit
 *      value : const bool
 *          Value of the bit for which the matrix acts non-trivially
 *
 * Returns:
 *      bool
 *          True if the bit is a control bit with this value
 */
static inline bool is_control_bit(const std::vector<complex128>& V, const std::size_t D, const std::size_t m, const bool value){
    for (std::size_t r = 0; r < D; ++r){
        const bool row_bit = (r & m) != 0;
        for (std::size_t c = 0; c < D; ++c){
            const complex128 x = V[r * D + c];
            if (row_bit != ((c & m) != 0)){
                if (x != 0.0) return false;
            }
            else if (row_bit != value){
                if (x != (r == c ? 1.0 : 0.0)) return false;
            }
        }
    }
    return true;
}

/**
 * Function that restricts a D x D matrix to the rows and columns where local bit b has the given value
 *
 * Inputs:
 *      V : const std::vector<complex128>&
 *          Reference to the matrix in row-major order
 *      D : const std::size_t
 *          Dimension of the matrix
 *      b : const std::size_t
 *          Local bit position
 *      value : const bool
 *          Value of the bit
 *
 * Returns:
 *      std::vector<complex128>
 *          (D/2) x (D/2) matrix in row-major order on the remaining bits
 */
static inline std::vector<complex128> restrict_to_bit(const std::vector<complex128>& V, const std::size_t D, const std::size_t b, const bool value){
    const std::size_t half = D >> 1;
    const std::size_t low = (std::size_t{1} << b) - 1;
    const std::size_t set = value ? (std::size_t{1} << b) : 0;
    std::vector<complex128> R(half * half);
    for (std::size_t r = 0; r < half; ++r){
        const std::size_t row = (r & low) | ((r & ~low) << 1) | set;
        for (std::size_t c = 0; c < half; ++c){
            const std::size_t col = (c & low) | ((c & ~low) << 1) | set;
            R[r * half + c] = V[row * D + col];
        }
    }
    return R;
}

/**
 * Function that applies a dense unitary operator on a fixed number of qubits and updates the state inplace
 *
 * Template parameters:
 *      K : std::size_t
 *          Number of target qubits (apply_unitary_gate uses 3 and 4); U is 2^K x 2^K and target_qubits holds K entries
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      dim : const std::size_t
 *          Length of the statevector
 *      U : const matrix&
 *          Reference to the dense unitary matrix
 *      target_qubits : const std::vector<std::size_t>&
 *          Reference to the vector containing the indices of the target qubits
 *      thread_count : const unsigned int
 *          Number of threads to use for parallelization
 *
 * Returns:
 *      None
 */
template <std::size_t K>
static inline void apply_dense_unitary_fixed(complex128* __restrict__ state, const std::size_t dim, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    constexpr std::size_t D = std::size_t{1} << K;
    double U_re[D][D], U_im[D][D];
    for (std::size_t r = 0; r < D; ++r){
        for (std::size_t c = 0; c < D; ++c){
            U_re[r][c] = U[r][c].real();
            U_im[r][c] = U[r][c].imag();
        }
    }
    std::size_t offsets[D];
    for (std::size_t l = 0; l < D; ++l){
        offsets[l] = 0;
        for (std::size_t b = 0; b < K; ++b){
            if ((l >> b) & 1) offsets[l] |= std::size_t{1} << target_qubits[b];
        }
    }
    std::size_t sorted_targets[K];
    std::copy(target_qubits.begin(), target_qubits.end(), sorted_targets);
    std::sort(sorted_targets, sorted_targets + K);
    const std::size_t groups = dim >> K;

    #pragma omp parallel for schedule(static) num_threads(thread_count) if(groups >= MIN_PARALLEL_GROUPS)
    for (std::size_t g = 0; g < groups; ++g){
        const std::size_t base = insert_zero_bits(g, sorted_targets, K);
        double v_real[D], v_imag[D];
        for (std::size_t c = 0; c < D; ++c){
            v_real[c] = state[base + offsets[c]].real();
            v_imag[c] = state[base + offsets[c]].imag();
        }
        for (std::size_t r = 0; r < D; ++r){
            double sum_real = 0.0, sum_imag = 0.0;
            for (std::size_t c = 0; c < D; ++c){
                sum_real += U_re[r][c] * v_real[c] - U_im[r][c] * v_imag[c];
                sum_imag += U_re[r][c] * v_imag[c] + U_im[r][c] * v_real[c];
            }
            state[base + offsets[r]] = complex128(sum_real, sum_imag);
        }
    }
}

/**
 * Function that applies a dense unitary operator on any number of qubits and updates the statevector inplace
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the statevector
 *      dim : const std::size_t
 *          Length of the statevector
 *      U : const matrix&
 *          Reference to the dense unitary operator
 *      target_qubits : const std::vector<std::size_t>&
 *          Reference to the vector containing the indices to the target qubits
 *      thread_count : const unsigned int
 *          Number of threads to use for parallelization
 *
 * Returns:
 *      None
 */
static inline void apply_dense_unitary_generic(complex128* __restrict__ state, const std::size_t dim, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t num_targets = target_qubits.size();
    const std::size_t D = std::size_t{1} << num_targets;
    std::vector<double> U_re(D * D), U_im(D * D);
    for (std::size_t r = 0; r < D; ++r){
        for (std::size_t c = 0; c < D; ++c){
            U_re[r * D + c] = U[r][c].real();
            U_im[r * D + c] = U[r][c].imag();
        }
    }
    std::vector<std::size_t> offsets(D, 0);
    for (std::size_t l = 0; l < D; ++l){
        for (std::size_t b = 0; b < num_targets; ++b){
            if ((l >> b) & 1) offsets[l] |= std::size_t{1} << target_qubits[b];
        }
    }
    std::vector<std::size_t> sorted_targets(target_qubits.begin(), target_qubits.end());
    std::sort(sorted_targets.begin(), sorted_targets.end());
    const std::size_t groups = dim >> num_targets;

    #pragma omp parallel num_threads(thread_count) if(groups >= MIN_PARALLEL_GROUPS)
    {
        std::vector<double> v_real(D), v_imag(D);
        #pragma omp for schedule(static)
        for (std::size_t g = 0; g < groups; ++g){
            const std::size_t base = insert_zero_bits(g, sorted_targets.data(), num_targets);
            for (std::size_t c = 0; c < D; ++c){
                v_real[c] = state[base + offsets[c]].real();
                v_imag[c] = state[base + offsets[c]].imag();
            }
            for (std::size_t r = 0; r < D; ++r){
                const double* __restrict__ row_real = &U_re[r * D];
                const double* __restrict__ row_imag = &U_im[r * D];
                double sum_real = 0.0, sum_imag = 0.0;
                #pragma omp simd reduction(+:sum_real, sum_imag)
                for (std::size_t c = 0; c < D; ++c){
                    sum_real += row_real[c] * v_real[c] - row_imag[c] * v_imag[c];
                    sum_imag += row_real[c] * v_imag[c] + row_imag[c] * v_real[c];
                }
                state[base + offsets[r]] = complex128(sum_real, sum_imag);
            }
        }
    }
}

/**
 * Function that applies an arbitrary unitary operator and updates the state inplace, with the kernel chosen as described at the start
 * of this code section
 *
 * Inputs:
 *      state : complex128*
 *          Pointer to the system statevector
 *      q1_null : const std::size_t
 *          Unused variable and kept for type signature consistency
 *      q2_null : const std::size_t
 *          Unused variable and kept for type signature consistency
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      theta : const double
 *          Unused variable and kept for type signature consistency
 *      U : const matrix&
 *          Reference to the unitary operator matrix
 *      target_qubits : const std::vector<std::size_t>&
 *          Reference to the vector containing the indices of the target qubits
 *      thread_count : const unsigned int
 *          Number of threads for parallelization
 *
 * Returns:
 *      None
 */
static inline void apply_unitary_gate(complex128* __restrict__ state, const std::size_t q1_null, const std::size_t q2_null, const std::size_t num_qubits, const double theta, const matrix& U, const std::vector<std::size_t>& target_qubits, cuint thread_count){
    const std::size_t num_targets = target_qubits.size();
    const std::size_t dim = std::size_t{1} << num_qubits;
    const std::size_t inner_dim = std::size_t{1} << num_targets;

    // Diagonal operators (including the identity) only change phases
    bool diagonal = true;
    for (std::size_t r = 0; r < inner_dim && diagonal; ++r){
        for (std::size_t c = 0; c < inner_dim; ++c){
            if (r != c && U[r][c] != 0.0){
                diagonal = false;
                break;
            }
        }
    }
    if (diagonal){
        apply_diagonal_matrix(state, dim, U, target_qubits, thread_count);
        return;
    }

    // Copy of the matrix in row-major order
    std::vector<complex128> V(inner_dim * inner_dim);
    for (std::size_t r = 0; r < inner_dim; ++r){
        for (std::size_t c = 0; c < inner_dim; ++c){
            V[r * inner_dim + c] = U[r][c];
        }
    }
    std::vector<std::size_t> targets(target_qubits.begin(), target_qubits.end());
    std::size_t sorted_fixed[64];
    std::size_t num_fixed = 0, pattern = 0;

    // Peel off control bits until a single target is left or no further control is found
    if (num_targets <= MAX_CONTROL_SEARCH_QUBITS){
        bool found = true;
        while (found && targets.size() > 1){
            found = false;
            const std::size_t D = std::size_t{1} << targets.size();
            for (std::size_t b = 0; b < targets.size() && !found; ++b){
                for (const bool value : {true, false}){
                    if (is_control_bit(V, D, std::size_t{1} << b, value)){
                        sorted_fixed[num_fixed++] = targets[b];
                        if (value) pattern |= std::size_t{1} << targets[b];
                        V = restrict_to_bit(V, D, b, value);
                        targets.erase(targets.begin() + b);
                        found = true;
                        break;
                    }
                }
            }
        }
    }
    const std::size_t num_remaining = targets.size();
    const std::size_t D = std::size_t{1} << num_remaining;
    const complex128 one(1.0, 0.0), zero(0.0, 0.0);

    // One target qubit (with or without controls)
    if (num_remaining == 1){
        const std::size_t o = std::size_t{1} << targets[0];
        const bool exchange = V[0] == zero && V[1] == one && V[2] == one && V[3] == zero;
        if (num_fixed == 0 && exchange){
            apply_X_gate(state, targets[0], targets[0], num_qubits, theta, U, target_qubits, thread_count);
        }
        else if (num_fixed == 0){
            const double u00_real = V[0].real(), u01_real = V[1].real(), u10_real = V[2].real(), u11_real = V[3].real();
            const double u00_imag = V[0].imag(), u01_imag = V[1].imag(), u10_imag = V[2].imag(), u11_imag = V[3].imag();
            for_each_pair(state, dim, o, thread_count, [=](complex128* __restrict__ s, const std::size_t i, const std::size_t j){
                const double a = s[i].real(), b = s[i].imag(), c = s[j].real(), d = s[j].imag();
                s[i] = complex128(u00_real * a - u00_imag * b + u01_real * c - u01_imag * d, u00_real * b + u00_imag * a + u01_real * d + u01_imag * c);
                s[j] = complex128(u10_real * a - u10_imag * b + u11_real * c - u11_imag * d, u10_real * b + u10_imag * a + u11_real * d + u11_imag * c);
            });
        }
        else {
            sorted_fixed[num_fixed++] = targets[0];
            std::sort(sorted_fixed, sorted_fixed + num_fixed);
            if (exchange){
                apply_exchange(state, dim, 0, o, sorted_fixed, num_fixed, pattern, thread_count);
            }
            else {
                apply_dense_pair(state, dim, V.data(), o, sorted_fixed, num_fixed, pattern, thread_count);
            }
        }
        return;
    }

    // Two target qubits (with or without controls)
    if (num_remaining == 2){
        sorted_fixed[num_fixed++] = targets[0];
        sorted_fixed[num_fixed++] = targets[1];
        std::sort(sorted_fixed, sorted_fixed + num_fixed);
        const std::size_t o1 = std::size_t{1} << targets[0], o2 = std::size_t{1} << targets[1];
        bool swap = true;
        for (std::size_t r = 0; r < D && swap; ++r){
            for (std::size_t c = 0; c < D; ++c){
                const bool entry = (r == c && (r == 0 || r == 3)) || (r == 1 && c == 2) || (r == 2 && c == 1);
                if (V[r * D + c] != (entry ? one : zero)){
                    swap = false;
                    break;
                }
            }
        }
        if (swap){
            apply_exchange(state, dim, o1, o2, sorted_fixed, num_fixed, pattern, thread_count);
        }
        else {
            apply_dense_quad(state, dim, V.data(), o1, o2, sorted_fixed, num_fixed, pattern, thread_count);
        }
        return;
    }

    // Three or more target qubits: dense application of the full matrix (controls are not exploited)
    if (num_targets == 3){
        apply_dense_unitary_fixed<3>(state, dim, U, target_qubits, thread_count);
    }
    else if (num_targets == 4){
        apply_dense_unitary_fixed<4>(state, dim, U, target_qubits, thread_count);
    }
    else {
        apply_dense_unitary_generic(state, dim, U, target_qubits, thread_count);
    }
}
