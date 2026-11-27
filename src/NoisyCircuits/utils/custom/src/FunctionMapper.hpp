/**
 * This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026
 * 
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.
 */

/**
 * This header file provides the map from a gate name to the function that applies the gate to a statevector.
 */

#pragma once
#include "TypeDefs.hpp"
#include "QuantumGates.hpp"
#include "NoiseApplication.hpp"

/**
 * Function that maps the gate name to the function that applies the gate to the state
 * 
 * Inputs:
 *      None
 * 
 * Returns:
 *      std::unordered_map<std::string, void(*)(complex128* __restrict__, const std::size_t, const std::size_t, const std::size_t, const double, const matrix&, const std::vector<std::size_t>&, cuint)>
 *          Map from the gate name ("x", "sx", "rz", "rx", "cz", "ecr", "rzz", "unitary", "h", "cx", "ry", "p", "swap") to the gate function
 *          of QuantumGates.hpp (the function pointer type is GateFunction in CacheBlocker.hpp)
 */
static inline std::unordered_map<std::string, void(*)(complex128* __restrict__, const std::size_t, const std::size_t, const std::size_t, const double, const matrix&, const std::vector<std::size_t>&, cuint)> gate_function_mapper(){
    std::unordered_map<std::string, void(*)(complex128* __restrict__, const std::size_t, const std::size_t, const std::size_t, const double, const matrix&, const std::vector<std::size_t>&, cuint)> gate_map;
    gate_map["x"] = apply_X_gate;
    gate_map["sx"] = apply_SX_gate;
    gate_map["rz"] = apply_RZ_gate;
    gate_map["rx"] = apply_RX_gate;
    gate_map["cz"] = apply_CZ_gate;
    gate_map["ecr"] = apply_ECR_gate;
    gate_map["rzz"] = apply_RZZ_gate;
    gate_map["unitary"] = apply_unitary_gate;
    gate_map["h"] = apply_H_gate;
    gate_map["cx"] = apply_CX_gate;
    gate_map["ry"] = apply_RY_gate;
    gate_map["p"] = apply_P_gate;
    gate_map["swap"] = apply_SWAP_gate;
    return gate_map;
}