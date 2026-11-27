/**
 * This header file implements the Monte-Carlo Wavefunction (MCWF) trajectory loop shared by the shared memory simulator (Simulator.cpp) and the MPI simulator (Executor.hpp).
 * The threads are split into groups. Each group evolves one trajectory at a time on its own statevector, and the threads of a group split the amplitudes of every noisy instruction between them.
 * The group size is chosen from the L3 cache available per core (auto_group_size, fit_group_size).
 */

#pragma once
#include "TypeDefs.hpp"
#include "NoiseApplication.hpp"
#include "NoiseParser.hpp"
#include "QuantumGates.hpp"
#include "CacheBlocker.hpp"
#include "FunctionMapper.hpp"
#include <atomic>
#include <memory>
#include <thread>
#include <cstdint>
#include <cstdio>
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#include <immintrin.h>
#define NC_CPU_RELAX() _mm_pause()
#else
#define NC_CPU_RELAX() ((void)0)
#endif
#if defined(__linux__)
#include <unistd.h>
#endif


/**
 * Struct for a reusable spinning barrier shared by the threads of one trajectory group
 *
 * wait() returns once `size` threads have called it. The last thread to arrive resets the counter and advances the generation.
 * Waiting threads spin with a pause instruction for 4096 iterations and then yield. With size == 1, wait() returns immediately.
 */
// Padding instead of alignas(64): new[] of an over-aligned type needs C++17 aligned allocation, which Apple Clang
// rejects when the deployment target is older than macOS 10.13 (common for Python builds on Intel Macs).
struct GroupBarrier{
    std::atomic<unsigned> counter{0};       // Threads that have arrived in the current generation
    char pad_counter[64];
    std::atomic<unsigned> generate{0};      // Generation number, advanced when all threads have arrived
    char pad_generate[64];
    unsigned size = 1;                      // Number of threads in the group
    void wait(){
        if (size == 1){
            return;
        }
        const unsigned gen = generate.load(std::memory_order_acquire);
        if (counter.fetch_add(1, std::memory_order_acq_rel) + 1 == size){
            counter.store(0, std::memory_order_relaxed);
            generate.fetch_add(1, std::memory_order_release);
            return;
        }
        unsigned spins = 0;
        while (generate.load(std::memory_order_acquire) == gen){
            if (++spins < 4096){
                NC_CPU_RELAX();
            }
            else {
                std::this_thread::yield();
            }
        }
    } 
};

/**
 * Function that maps a pair index to the index of the pair's amplitude with target bit 0 by inserting a zero bit at the target position
 *
 * Inputs:
 *      p : const std::size_t
 *          Pair index, 0 <= p < 2^(n-1)
 *      st : const std::size_t
 *          Stride 2^q of the target qubit q
 *
 * Returns:
 *      std::size_t
 *          Index of the amplitude with target bit 0; the amplitude with target bit 1 is at this index + st
 */
static inline std::size_t pair_index(const std::size_t p, const std::size_t st){
    return (p & (st - 1)) | ((p & ~(st - 1)) << 1);
}

/**
 * Function that maps a quad index to the index of the quad's amplitude with both target bits 0 by inserting zero bits at both target positions
 *
 * Inputs:
 *      g : const std::size_t
 *          Quad index, 0 <= g < 2^(n-2)
 *      low : const std::size_t
 *          Stride of the lower target qubit
 *      high : const std::size_t
 *          Stride of the higher target qubit (low < high)
 *
 * Returns:
 *      std::size_t
 *          Index i0 of the amplitude with both target bits 0; the other three amplitudes are at i0 + s1, i0 + s2 and i0 + s1 + s2
 */
static inline std::size_t quad_index(const std::size_t g, const std::size_t low, const std::size_t high){
    const std::size_t g_l = (g & (low - 1)) | ((g & ~(low - 1)) << 1);
    return (g_l & (high - 1)) | ((g_l & ~(high - 1)) << 1);
}

/**
 * Function that computes one thread's partial sums of the reduced density matrix of the target qubit(s) over the pairs (1 target) or quads (2 targets) with index in [u0, u1)
 *
 * Inputs:
 *      s : const complex128*
 *          Pointer to the statevector
 *      num_targets : const std::size_t
 *          Number of target qubits (1 or 2)
 *      s1 : const std::size_t
 *          Stride 2^q of the first target qubit (qubits[0])
 *      s2 : const std::size_t
 *          Stride of the second target qubit (unused for 1 target)
 *      u0 : const std::size_t
 *          First pair/quad index of this thread
 *      u1 : const std::size_t
 *          End (exclusive) of the pair/quad index range of this thread
 *      out : double*
 *          Output buffer for 4 (1 target) or 16 (2 targets) values
 *
 * Returns:
 *      None
 *
 * Notes:
 *      With rho_jk = sum psi_j conj(psi_k) over the range, and local basis index 1 = first target set, 2 = second target set, the output is
 *      {rho_00, rho_11, Re rho_01, Im rho_01} for 1 target and
 *      {rho_00, rho_11, rho_22, rho_33, Re/Im of rho_01, rho_02, rho_03, rho_12, rho_13, rho_23} for 2 targets.
 *      The sum of the outputs of all threads of a group is the full reduced density matrix (see rho_from_sum).
 */
static inline void partial_rho(const complex128* __restrict__ s, const std::size_t num_targets, const std::size_t s1, const std::size_t s2, const std::size_t u0, const std::size_t u1, double* __restrict__ out){
    if (num_targets == 1){
        double r00 = 0.0, r11 = 0.0, rr = 0.0, ri = 0.0;
        std::size_t p = u0;
        while (p < u1){
            const std::size_t end_run = (s1 >= 4) ? std::min(u1, (p | (s1 - 1)) + 1) : p + 1;
            const std::size_t length = end_run - p;
            const double* __restrict__ x = reinterpret_cast<const double*>(s + pair_index(p, s1));
            const double* __restrict__ y = reinterpret_cast<const double*>(s + pair_index(p, s1) + s1);
            #pragma omp simd reduction(+:r00, r11, rr, ri)
            for (std::size_t k = 0; k < length; ++k){
                const double a = x[2 * k], b = x[2 * k + 1], c = y[2 * k], d = y[2 * k + 1];
                r00 += a * a + b * b;
                r11 += c * c + d * d;
                rr += a * c + b * d;
                ri += b * c - a * d;
            }
            p = end_run;
        }
        out[0] = r00;
        out[1] = r11;
        out[2] = rr;
        out[3] = ri;
        return;
    }
    const std::size_t low = std::min(s1, s2), high = std::max(s1, s2);
    double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
    double r01_r = 0.0, r01_i = 0.0, r02_r = 0.0, r02_i = 0.0, r03_r = 0.0, r03_i = 0.0;
    double r12_r = 0.0, r12_i = 0.0, r13_r = 0.0, r13_i = 0.0, r23_r = 0.0, r23_i = 0.0;
    std::size_t g = u0;
    while (g < u1){
        const std::size_t end_run = (low >= 4) ? std::min(u1, (g | (low - 1)) + 1) : g + 1;
        const std::size_t length = end_run - g;
        const std::size_t i0 = quad_index(g, low, high);
        const double* __restrict__ v0 = reinterpret_cast<const double*>(s + i0);
        const double* __restrict__ v1 = reinterpret_cast<const double*>(s + i0 + s1);
        const double* __restrict__ v2 = reinterpret_cast<const double*>(s + i0 + s2);
        const double* __restrict__ v3 = reinterpret_cast<const double*>(s + i0 + s1 + s2);
        #pragma omp simd reduction(+:d0, d1, d2, d3, r01_r, r01_i, r02_r, r02_i, r03_r, r03_i, r12_r, r12_i, r13_r, r13_i, r23_r, r23_i)
        for (std::size_t k = 0; k < length; ++k){
            const double x0 = v0[2 * k], y0 = v0[2 * k + 1], x1 = v1[2 * k], y1 = v1[2 * k + 1];
            const double x2 = v2[2 * k], y2 = v2[2 * k + 1], x3 = v3[2 * k], y3 = v3[2 * k + 1];
            d0 += x0 * x0 + y0 * y0;
            d1 += x1 * x1 + y1 * y1;
            d2 += x2 * x2 + y2 * y2;
            d3 += x3 * x3 + y3 * y3;
            r01_r += x0 * x1 + y0 * y1;
            r01_i += y0 * x1 - x0 * y1;
            r02_r += x0 * x2 + y0 * y2;
            r02_i += y0 * x2 - x0 * y2;
            r03_r += x0 * x3 + y0 * y3;
            r03_i += y0 * x3 - x0 * y3;
            r12_r += x1 * x2 + y1 * y2;
            r12_i += y1 * x2 - x1 * y2;
            r13_r += x1 * x3 + y1 * y3;
            r13_i += y1 * x3 - x1 * y3;
            r23_r += x2 * x3 + y2 * y3;
            r23_i += y2 * x3 - x2 * y3;
        }
        g = end_run;
    }
    const double v[16] = {d0, d1, d2, d3, r01_r, r01_i, r02_r, r02_i, r03_r, r03_i, r12_r, r12_i, r13_r, r13_i, r23_r, r23_i};
    std::copy(v, v+ 16, out);
}

/**
 * Function that builds the reduced density matrix of the target qubit(s) from the summed partial_rho values
 *
 * Inputs:
 *      num_targets : const std::size_t
 *          Number of target qubits (1 or 2)
 *      v : const double*
 *          Summed partial_rho output of all threads of the group (4 or 16 values, same layout)
 *      rho : complex128*
 *          Output reduced density matrix (2x2 or 4x4, row-major, Hermitian)
 *
 * Returns:
 *      None
 */
static inline void rho_from_sum(const std::size_t num_targets, const double* v, complex128* rho){
    if (num_targets == 1){
        rho[0] = complex128(v[0], 0.0);
        rho[1] = complex128(v[2], v[3]);
        rho[2] = complex128(v[2], -v[3]);
        rho[3] = complex128(v[1], 0.0);
        return;
    }
    rho[0] = complex128(v[0], 0.0);
    rho[1] = complex128(v[4], v[5]);
    rho[2] = complex128(v[6], v[7]);
    rho[3] = complex128(v[8], v[9]);
    rho[4] = complex128(v[4], -v[5]);
    rho[5] = complex128(v[1], 0.0);
    rho[6] = complex128(v[10], v[11]);
    rho[7] = complex128(v[12], v[13]);
    rho[8] = complex128(v[6], -v[7]);
    rho[9] = complex128(v[10], -v[11]);
    rho[10] = complex128(v[2], 0.0);
    rho[11] = complex128(v[14], v[15]);
    rho[12] = complex128(v[8], -v[9]);
    rho[13] = complex128(v[12], -v[13]);
    rho[14] = complex128(v[14], -v[15]);
    rho[15] = complex128(v[3], 0.0);
}

/**
 * Function that samples one Kraus operator of the channel and fuses it with the gate: A = K_c U / sqrt(p_c) with p_c = Tr(K_c^dagger K_c rho)
 *
 * Inputs:
 *      channel : const KrausChannel&
 *          Kraus channel of the instruction (num_targets 1 or 2)
 *      rho : const complex128*
 *          Reduced density matrix of the target qubit(s) after the gate (U rho U^dagger), row-major
 *      gate : const complex128*
 *          Gate matrix U (d x d, row-major, d = 2^num_targets)
 *      engine : std::mt19937_64&
 *          RNG engine of the trajectory; every thread of a group holds an identical engine and the same rho, so all threads draw the same operator
 *      A : complex128*
 *          Output matrix (d x d, row-major) to apply to the statevector
 *
 * Returns:
 *      None
 */
static inline void select_operator(const KrausChannel& channel, const complex128* __restrict__ rho, const complex128* __restrict__ gate, std::mt19937_64& engine, complex128* __restrict__ A){
    const std::size_t d = std::size_t{1} << channel.num_targets;
    std::vector<double> probs_list;
    get_kraus_probs(channel, rho, probs_list);
    std::discrete_distribution<> dist(probs_list.begin(), probs_list.end());
    const std::size_t c = dist(engine);
    matrix_mult(channel.kraus.data() + c * d * d, gate, A, d);
    const double one_by_sqrt_p = 1.0 / std::sqrt(probs_list[c]);
    for (std::size_t e = 0; e < d * d; ++e){
        A[e] *= one_by_sqrt_p;
    }
}

/**
 * Function that applies a 2x2 or 4x4 matrix inplace to the pairs (1 target) or quads (2 targets) with index in [u0, u1)
 *
 * Inputs:
 *      s : complex128*
 *          Pointer to the statevector
 *      num_targets : const std::size_t
 *          Number of target qubits (1 or 2)
 *      s1 : const std::size_t
 *          Stride 2^q of the first target qubit (qubits[0])
 *      s2 : const std::size_t
 *          Stride of the second target qubit (unused for 1 target)
 *      u0 : const std::size_t
 *          First pair/quad index of this thread
 *      u1 : const std::size_t
 *          End (exclusive) of the pair/quad index range of this thread
 *      A : const complex128*
 *          Matrix to apply (row-major, local basis as in partial_rho)
 *
 * Returns:
 *      None
 */
static inline void apply_range(complex128* __restrict__ s, const std::size_t num_targets, const std::size_t s1, const std::size_t s2, const std::size_t u0, const std::size_t u1, const complex128* __restrict__ A){
    if (num_targets == 1){
        const double a00_r = A[0].real(), a00_i = A[0].imag(), a01_r = A[1].real(), a01_i = A[1].imag();
        const double a10_r = A[2].real(), a10_i = A[2].imag(), a11_r = A[3].real(), a11_i = A[3].imag();
        std::size_t p = u0;
        while (p < u1){
            const std::size_t end_run = (s1 >= 4) ? std::min(u1, (p | (s1 - 1)) + 1) : p + 1;
            const std::size_t length = end_run - p;
            double* __restrict__ x = reinterpret_cast<double*>(s + pair_index(p, s1));
            double* __restrict__ y = reinterpret_cast<double*>(s + pair_index(p, s1) + s1);
            #pragma omp simd
            for (std::size_t k = 0; k < length; ++k){
                const double a = x[2 * k], b = x[2 * k + 1], c = y[2 * k], d = y[2 * k + 1];
                x[2 * k] = a00_r * a - a00_i * b + a01_r * c - a01_i * d;
                x[2 * k + 1] = a00_r * b + a00_i * a + a01_r * d + a01_i * c;
                y[2 * k] = a10_r * a - a10_i * b + a11_r * c - a11_i * d;
                y[2 * k + 1] = a10_r * b + a10_i * a + a11_r * d + a11_i * c;
            }
            p = end_run;
        }
        return;
    }
    double Ar[16], Ai[16];
    for (int e = 0; e < 16; ++e){
        Ar[e] = A[e].real();
        Ai[e] = A[e].imag();
    }
    const std::size_t low = std::min(s1, s2), high = std::max(s1, s2), s12 = s1 + s2;
    std::size_t g = u0;
    while (g < u1){
        const std::size_t end_run = (low >= 4) ? std::min(u1, (g | (low - 1)) + 1) : g + 1;
        const std::size_t length = end_run - g;
        const std::size_t i0 = quad_index(g, low, high);
        double* __restrict__ v0 = reinterpret_cast<double*>(s + i0);
        double* __restrict__ v1 = reinterpret_cast<double*>(s + i0 + s1);
        double* __restrict__ v2 = reinterpret_cast<double*>(s + i0 + s2);
        double* __restrict__ v3 = reinterpret_cast<double*>(s + i0 + s12);
        #pragma omp simd
        for (std::size_t k = 0; k < length; ++k){
            const double xr[4] = {v0[2 * k], v1[2 * k], v2[2 * k], v3[2 * k]};
            const double xi[4] = {v0[2 * k + 1], v1[2 * k + 1], v2[2 * k + 1], v3[2 * k + 1]};
            double yr[4], yi[4];
            for (int r = 0; r < 4; ++r){
                yr[r] = Ar[4 * r] * xr[0] - Ai[4 * r] * xi[0] + Ar[4 * r + 1] * xr[1] - Ai[4 * r + 1] * xi[1] + Ar[4 * r + 2] * xr[2] - Ai[4 * r + 2] * xi[2] + Ar[4 * r + 3] * xr[3] - Ai[4 * r + 3] * xi[3];
                yi[r] = Ar[4 * r] * xi[0] + Ai[4 * r] * xr[0] + Ar[4 * r + 1] * xi[1] + Ai[4 * r + 1] * xr[1] + Ar[4 * r + 2] * xi[2] + Ai[4 * r + 2] * xr[2] + Ar[4 * r + 3] * xi[3] + Ai[4 * r + 3] * xr[3];
            }
            v0[2 * k] = yr[0];
            v1[2 * k] = yr[1];
            v2[2 * k] = yr[2];
            v3[2 * k] = yr[3];
            v0[2 * k + 1] = yi[0];
            v1[2 * k + 1] = yi[1];
            v2[2 * k + 1] = yi[2];
            v3[2 * k + 1] = yi[3];
        }
        g = end_run;
    }
}

/**
 * Function that counts the CPUs in a Linux CPU list file (sysfs format such as "0-3,8-11")
 *
 * Inputs:
 *      path : const char*
 *          Path of the CPU list file
 *
 * Returns:
 *      unsigned
 *          Number of CPUs in the list, or 0 if the file cannot be opened
 */
static inline unsigned read_count_from_list(const char* path){
    FILE* f = std::fopen(path, "r");
    if (f == nullptr){
        return 0;
    }
    unsigned count = 0, a = 0, b = 0;
    char sep = 0;
    while (std::fscanf(f, "%u", &a) == 1){
        b = a;
        if (std::fscanf(f, "%c", &sep) == 1 && sep == '-'){
            if (std::fscanf(f, "%u", &b) != 1){
                break;
            }
            if (std::fscanf(f, "%c", &sep) != 1){
                sep = 0;
            }
        }
        count += b - a + 1;
        if (sep != ','){
            break;
        }
    }
    std::fclose(f);
    return count;
}

/**
 * Function that chooses the number of threads that share one trajectory (group size) from the L3 cache available per core
 *
 * Inputs:
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      thread_count : const unsigned
 *          Total number of threads
 *
 * Returns:
 *      unsigned
 *          Group size. On Linux, with D = number of CPUs in NUMA node 0 (thread_count if unknown or larger): the smallest divisor of D
 *          whose share of L3 (gs * L3 size / CPUs sharing the L3 of cpu 0) holds 24 bytes per amplitude (statevector and accumulator),
 *          or D if no divisor is large enough. 1 if the L3 size or its CPU list cannot be read, and always on other systems.
 *          The result is not adapted to thread_count or the number of trajectories; fit_group_size does that.
 */
static inline unsigned auto_group_size(const std::size_t num_qubits, const unsigned thread_count){
#if !defined(__linux__)
    // Cache and NUMA detection below uses glibc sysconf and Linux sysfs. Elsewhere (macOS, Windows): one thread per trajectory.
    (void)num_qubits;
    (void)thread_count;
    return 1;
#else
    const long l3_bytes = sysconf(_SC_LEVEL3_CACHE_SIZE);
    const unsigned l3_cpus = read_count_from_list("/sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list");
    unsigned domain_cores = read_count_from_list("/sys/devices/system/node/node0/cpulist");
    if (l3_bytes <= 0 || l3_cpus == 0){
        return 1;
    }
    if (domain_cores == 0 || domain_cores > thread_count){
        domain_cores = thread_count;
    }
    const double per_core_l3 = static_cast<double>(l3_bytes) / l3_cpus;
    const double working_set = 24.0 * static_cast<double>(std::size_t{1} << num_qubits);
    const unsigned needed = static_cast<unsigned>(std::ceil(working_set / per_core_l3));
    for (unsigned gs = std::max(1u, needed); gs <= domain_cores; ++gs){
        if (domain_cores % gs == 0){
            return gs;
        }
    }
    return domain_cores;
#endif
}

/**
 * Struct that holds the noise data of one instruction for the trajectory loop
 */
struct NoiseInstruction{
    const KrausChannel* channel = nullptr;      // Kraus channel in NoisePlan::channels; num_targets == 0 marks a noiseless instruction (applied by its gate function)
    std::array<complex128, 16> gate{};          // Gate matrix (d x d, row-major, d = 2^num_targets) fused with the sampled Kraus operator; unused when noiseless
};

/**
 * Function to look up the gate function of each instruction once, before execution
 * 
 * Inputs:
 *      instruction_list : const std::vector<ItemEntry>&
 *          Reference to the list of instructions that are required to build the quantum circuit.
 * 
 * Returns:
 *      std::vector<GateFunction>
 *          Gate functions, entry g applies instruction g
 *
 * Throws:
 *      std::invalid_argument
 *          - An instruction's gate name is not in gate_function_mapper
 */
static inline std::vector<GateFunction> resolve_gate_functions(const std::vector<ItemEntry>& instruction_list){
    const auto gate_map = gate_function_mapper();
    std::vector<GateFunction> gate_functions;
    gate_functions.reserve(instruction_list.size());
    for (const ItemEntry& instruction : instruction_list){
        const auto gate = gate_map.find(instruction.gate_name);
        if (gate == gate_map.end()){
            throw std::invalid_argument("Unsupported Gate: " + instruction.gate_name);
        }
        gate_functions.push_back(gate->second);
    }
    return gate_functions;
}

/**
 * Function that computes the matrix of a named gate on its target qubit(s) by applying the gate function to each basis state
 * 
 * Inputs:
 *      gate_function : const GateFunction
 *          Function to apply the gate
 *      instruction : const ItemEntry&
 *          Reference to the instruction (a named gate, not "unitary")
 *      num_targets : const std::size_t
 *          Number of target qubits (1 or 2)
 *      U : complex128*
 *          Output buffer for the gate matrix (2^num_targets x 2^num_targets, row-major); local basis bit 0 = qubits[0], bit 1 = qubits[1]
 * 
 * Returns:
 *      None
 */
static inline void get_gate_matrix(const GateFunction gate_function, const ItemEntry& instruction, const std::size_t num_targets, complex128* __restrict__ U){
    const std::size_t dim = std::size_t{1} << num_targets;
    complex128 column_vector[4];
    for (std::size_t c = 0; c < dim; ++c){
        std::fill(column_vector, column_vector + dim, complex128(0.0, 0.0));
        column_vector[c] = complex128(1.0, 0.0);
        gate_function(column_vector, 0, num_targets - 1, num_targets, instruction.params, instruction.unitary_matrix, instruction.qubits, 1);
        for (std::size_t r = 0; r < dim; ++r){
            U[r * dim + c] = column_vector[r];
        }
    }
}

/**
 * Everything the trajectory loop needs besides the instructions: gate function, Kraus channel and gate matrix per instruction.
 * noise_instructions point into channels, so a plan must not be copied or have channels modified after build_noise_plan.
 */
struct NoisePlan{
    std::vector<GateFunction> gate_functions;
    std::vector<KrausChannel> channels;
    std::vector<NoiseInstruction> noise_instructions;
};

/**
 * Function that resolves the gate functions, builds one Kraus channel per distinct Kraus set and the gate matrix of every noisy instruction
 *
 * Inputs:
 *      instruction_list : const std::vector<ItemEntry>&
 *          Reference to the instructions of the circuit
 *      single_qubit_instructions : const std::vector<noise_map>&
 *          Reference to the single qubit noise instructions
 *      two_qubit_instructions : const noise_map2q&
 *          Reference to the two qubit noise instructions
 *      plan : NoisePlan&
 *          Output plan
 *
 * Returns:
 *      None
 */
static inline void build_noise_plan(const std::vector<ItemEntry>& instruction_list, const std::vector<noise_map>& single_qubit_instructions, const noise_map2q& two_qubit_instructions, NoisePlan& plan){
    plan.gate_functions = resolve_gate_functions(instruction_list);
    std::unordered_map<const std::vector<matrix>*, std::size_t> channel_index;
    std::vector<std::size_t> instruction_channel(instruction_list.size(), 0);
    plan.channels.assign(1, KrausChannel{});
    for (std::size_t g = 0; g < instruction_list.size(); ++g){
        const ItemEntry& instruction = instruction_list[g];
        if (instruction.gate_name == "unitary"){
            continue;
        }
        const std::vector<matrix>* operators = &get_matrix_list_for_instruction(instruction.gate_name, single_qubit_instructions, two_qubit_instructions, instruction.qubits[0], second_qubit(instruction.qubits));
        const auto found_index_in_channel = channel_index.find(operators);
        if (found_index_in_channel != channel_index.end()){
            instruction_channel[g] = found_index_in_channel -> second;
        }
        else {
            channel_index.emplace(operators, plan.channels.size());
            instruction_channel[g] = plan.channels.size();
            plan.channels.push_back(build_channel(*operators));
        }
    }
    plan.noise_instructions.assign(instruction_list.size(), NoiseInstruction{});
    for (std::size_t g = 0; g < instruction_list.size(); ++g){
        plan.noise_instructions[g].channel = &plan.channels[instruction_channel[g]];
        if (plan.noise_instructions[g].channel -> num_targets > 0){
            get_gate_matrix(plan.gate_functions[g], instruction_list[g], plan.noise_instructions[g].channel -> num_targets, plan.noise_instructions[g].gate.data());
        }
    }
}

/**
 * Function that raises the group size when there are fewer trajectories than groups (whole groups would idle otherwise)
 *
 * Inputs:
 *      group_size : unsigned
 *          Group size from auto_group_size
 *      thread_count : const unsigned
 *          Total number of threads
 *      num_trajectories : const unsigned
 *          Number of trajectories to run with these threads
 *
 * Returns:
 *      unsigned
 *          Group size so that the number of groups does not exceed the number of trajectories (a divisor of thread_count when raised)
 */
static inline unsigned fit_group_size(unsigned group_size, const unsigned thread_count, const unsigned num_trajectories){
    group_size = std::max(1u, std::min(group_size, thread_count));
    const unsigned trajectories = std::max(1u, num_trajectories);
    if (thread_count / group_size <= trajectories){
        return group_size;
    }
    group_size = (thread_count + trajectories - 1) / trajectories;
    while (thread_count % group_size != 0){
        ++group_size;
    }
    return group_size;
}

/**
 * Function that runs MCWF trajectories on groups of threads and passes the per-basis-state sum of the trajectory probabilities to a sink
 *
 * The thread_count threads form thread_count / group_size groups (threads left over idle during the trajectories). Group g runs the trajectories
 * t = g, g + num_groups, ... Trajectory t starts from |0...0> with the RNG seed 42 + seed_offset + t. Noiseless instructions are applied by one thread
 * of the group with the gate function; for noisy instructions the group computes the reduced density matrix after the gate, samples a Kraus operator
 * and applies the fused (K_c U) / sqrt(p_c) on all its threads. Every group allocates a statevector and an accumulator of 2^num_qubits entries.
 *
 * Template parameters:
 *      Sink : callable as sink(std::size_t i, double sum), called exactly once per basis index i, concurrently from the OpenMP threads
 *
 * Inputs:
 *      instruction_list : const std::vector<ItemEntry>&
 *          Reference to the instructions of the circuit
 *      gate_functions : const std::vector<GateFunction>&
 *          Gate function of each instruction (NoisePlan::gate_functions)
 *      noise_instructions : const std::vector<NoiseInstruction>&
 *          Kraus channel and gate matrix of each instruction (NoisePlan::noise_instructions)
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      num_trajectories : const unsigned
 *          Number of trajectories to run
 *      seed_offset : const unsigned
 *          Index of the first trajectory; trajectory t uses the seed 42 + seed_offset + t
 *      thread_count : const unsigned
 *          Total number of threads
 *      group_size : unsigned
 *          Threads per trajectory, clamped to [1, thread_count]
 *      sink : Sink
 *          Receives, for each basis index i, the sum over all trajectories of |psi_i|^2 (not averaged)
 *
 * Returns:
 *      None
 */
template<typename Sink>
static void run_grouped_trajectories(const std::vector<ItemEntry>& instruction_list, const std::vector<GateFunction>& gate_functions, const std::vector<NoiseInstruction>& noise_instructions, const std::size_t num_qubits, const unsigned num_trajectories, const unsigned seed_offset, const unsigned thread_count, unsigned group_size, Sink sink){
    const std::size_t dim = std::size_t{1} << num_qubits;
    group_size = std::max(1u, std::min(group_size, thread_count));
    const unsigned num_groups = thread_count / group_size;
    std::unique_ptr<GroupBarrier[]> barriers(new GroupBarrier[num_groups]);
    for (unsigned g = 0; g < num_groups; ++g){
        barriers[g].size = group_size;
    }
    constexpr std::size_t SLOT = 32;
    std::unique_ptr<double[]> partial_storage(new double[std::size_t{num_groups} * group_size * SLOT + 8]);
    double* partials = reinterpret_cast<double*>((reinterpret_cast<std::uintptr_t>(partial_storage.get()) + 63) & ~std::uintptr_t{63});
    std::vector<std::vector<complex128>> states(num_groups);
    std::vector<std::vector<double>> accumulators(num_groups);
    #pragma omp parallel num_threads(thread_count)
    {
        const unsigned tid = omp_get_thread_num();
        const unsigned g = tid / group_size;
        const unsigned r = tid % group_size;
        if (g < num_groups){
            GroupBarrier& barrier = barriers[g];
            if (r == 0){
                states[g].assign(dim, complex128(0.0, 0.0));
                accumulators[g].assign(dim, 0.0);
            }
            barrier.wait();
            complex128* __restrict__ s = states[g].data();
            double* __restrict__ acc = accumulators[g].data();
            double* group_partials = partials + std::size_t{g} * group_size * SLOT;
            double* my_partial = group_partials + std::size_t{r} * SLOT;
            const std::size_t lo = dim * r / group_size, hi = dim * (r + 1) / group_size;
            for (unsigned t = g; t < num_trajectories; t += num_groups){
                std::mt19937_64 engine(static_cast<unsigned int>(42 + seed_offset + t));
                std::fill(s + lo, s + hi, complex128(0.0, 0.0));
                if (lo == 0){
                    s[0] = complex128(1.0, 0.0);
                }
                for (std::size_t gi = 0; gi < instruction_list.size(); ++gi){
                    barrier.wait();
                    const ItemEntry& instruction = instruction_list[gi];
                    const std::vector<std::size_t>& qubits = instruction.qubits;
                    const std::size_t q2 = second_qubit(qubits);
                    const KrausChannel& channel = *noise_instructions[gi].channel;
                    if (channel.num_targets == 0){
                        if (r == 0){
                            gate_functions[gi](s, qubits[0], q2, num_qubits, instruction.params, instruction.unitary_matrix, qubits, 1);
                        }
                        continue;
                    }
                    const std::size_t nt = channel.num_targets;
                    const std::size_t s1 = std::size_t{1} << qubits[0];
                    const std::size_t s2 = std::size_t{1} << q2;
                    const std::size_t units = dim >> nt;
                    const std::size_t u0 = units * r / group_size, u1 = units * (r + 1) / group_size;
                    partial_rho(s, nt, s1, s2, u0, u1, my_partial);
                    barrier.wait();
                    double sums[16] = {0.0};
                    const std::size_t nv = (nt == 1) ? 4 : 16;
                    for (unsigned m = 0; m < group_size; ++m){
                        const double* p = group_partials + std::size_t{m} * SLOT;
                        for (std::size_t e = 0; e < nv; ++e){
                            sums[e] += p[e];
                        }
                    }
                    complex128 rho[16], A[16];
                    rho_from_sum(nt, sums, rho);
                    update_reduced_density_matrix(rho, noise_instructions[gi].gate.data(), std::size_t{1} << nt);
                    select_operator(channel, rho, noise_instructions[gi].gate.data(), engine, A);
                    apply_range(s, nt, s1, s2, u0, u1, A);
                }
                barrier.wait();
                #pragma omp simd
                for (std::size_t i = lo; i < hi; ++i){
                    acc[i] += s[i].real() * s[i].real() + s[i].imag() * s[i].imag();
                }
            }
        }
        #pragma omp barrier
        #pragma omp for schedule(static)
        for (std::size_t i = 0; i < dim; ++i){
            double sum = 0.0;
            for (unsigned g2 = 0; g2 < num_groups; ++g2){
                sum += accumulators[g2][i];
            }
            sink(i, sum);
        }
    }
}

/**
 * Function that runs all MCWF trajectories in this process (shared memory solver, seeds 42 + t) and adds the trajectory-averaged probabilities to state
 *
 * Inputs:
 *      instruction_list : const std::vector<ItemEntry>&
 *          Reference to the instructions of the circuit
 *      gate_functions : const std::vector<GateFunction>&
 *          Gate function of each instruction (NoisePlan::gate_functions)
 *      noise_instructions : const std::vector<NoiseInstruction>&
 *          Kraus channel and gate matrix of each instruction (NoisePlan::noise_instructions)
 *      state : complex128*
 *          Output array of 2^num_qubits entries. The averaged probability of basis state i is added (+=) to the real part of state[i],
 *          so the array must be zero on entry; imaginary parts are left unchanged
 *      num_qubits : const std::size_t
 *          Total number of qubits in the circuit
 *      num_trajectories : const unsigned
 *          Number of trajectories (must be > 0)
 *      thread_count : const unsigned
 *          Total number of threads
 *      group_size : const unsigned
 *          Threads per trajectory (see fit_group_size)
 *
 * Returns:
 *      None
 */
static inline void monte_carlo_wavefunction_grouped(const std::vector<ItemEntry>& instruction_list, const std::vector<GateFunction>& gate_functions, const std::vector<NoiseInstruction>& noise_instructions, complex128* __restrict__ state, const std::size_t num_qubits, const unsigned num_trajectories, const unsigned thread_count, const unsigned group_size){
    const double averaging_factor = 1.0 / static_cast<double>(num_trajectories);
    run_grouped_trajectories(instruction_list, gate_functions, noise_instructions, num_qubits, num_trajectories, 0u, thread_count, group_size, [state, averaging_factor](const std::size_t i, const double sum){
        state[i] += complex128(sum * averaging_factor, 0.0);
    });
}