# This code is part of NoisyCircuits, (C) Sathyamurthy Hegde 2025, 2026

# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License.You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0 or at the root directory of this repository.

"""
This module provides the SWAP routing used by the gate decompositions. It takes the connectivity of the qubits (an undirected adjacency dictionary) as input, finds shortest paths between qubits with a breadth-first search and generates the SWAP sequences that bring two qubits next to each other with the least possible number of SWAP operations. It is not meant to be used as a standalone module, but could be used to determine qubit connection paths for a given qubit layout which is provided as a dictionary.
"""
from collections import deque


class QubitCouplingMap:
    """
    Class that computes shortest paths (breadth-first search) and SWAP sequences on a given qubit connectivity, so that two qubits can be brought next to each other with the least possible number of SWAP operations.

    Parameters
    ----------
    num_qubits : int
        Total number of qubits in the system that are utilized.
    connectivity : dict
        Undirected adjacency of the qubits, ``{q: [neighbours]}``.

    Attributes
    ----------
    logical_to_physical : dict[int, int]
        Current position of each logical qubit. Identity outside `generate_swap_sequence`.
    physical_to_logical : dict[int, int]
        Inverse of logical_to_physical.
    """
    def __init__(self,
                 num_qubits:int,
                 connectivity:dict)->None:
        """
        Initializes the QubitCouplingMap class.
        """
        self.num_qubits = num_qubits
        self.connectivity = connectivity
        self.logical_to_physical = {i: i for i in range(num_qubits)}
        self.physical_to_logical = {i: i for i in range(num_qubits)}

    def find_shortest_path(self, 
                           start:int, 
                           end:int)->list:
        """
        Find the shortest path between two qubits using BFS.
        
        Parameters
        ----------
        start : int
            Starting qubit (physical position).
        end : int
            Target qubit (physical position).

        Returns
        -------
        list
            Path from start to end qubit, both included (``[start]`` if start == end).
        
        Raises
        ------
        ValueError
            If no path is found between the qubits
        """
        if start == end:
            return [start]
            
        # Use connectivity map directly as it's already in adjacency list format
        # Ensure all qubits are represented in the graph
        graph = {i: [] for i in range(self.num_qubits)}
        for qubit, neighbors in self.connectivity.items():
            graph[qubit] = neighbors
        
        # BFS to find shortest path
        queue = deque([(start, [start])])
        visited = {start}
        
        while queue:
            current, path = queue.popleft()
            
            for neighbor in graph[current]:
                if neighbor == end:
                    return path + [neighbor]
                    
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        
        raise ValueError(f"No path found between qubits {start} and {end}")

    def generate_swap_sequence(self, 
                               logical_control:int, 
                               logical_target:int
                            )->tuple:
        """
        Generate SWAP sequence to bring qubits close enough for interaction.

        Only the target moves: it is swapped step by step along a shortest path until it is next to the control. The mapping is reset to the identity before returning, so the caller is expected to apply the reverse swaps after the gate.

        Parameters
        ----------
        logical_control : int
            Logical control qubit
        logical_target : int
            Logical target qubit

        Returns
        -------
        tuple[list[tuple[int, int]], list[tuple[int, int]], int, int]
            (forward_swaps, reverse_swaps, final_control_pos, final_target_pos): forward_swaps are pairs of physical positions to swap in order; reverse_swaps is forward_swaps reversed; final_control_pos and final_target_pos are the physical positions of the two qubits after the forward swaps. If the qubits are already coupled, both lists are empty and the current positions are returned.

        Raises
        ------
        ValueError
            If no path is found between the qubits (from `find_shortest_path`).
        """
        # Get current physical positions
        control_pos = self.logical_to_physical[logical_control]
        target_pos = self.logical_to_physical[logical_target]
        
        # Check if they're already connected
        if target_pos in self.connectivity.get(control_pos, []) or control_pos in self.connectivity.get(target_pos, []):
            return [], [], control_pos, target_pos
        
        # Find shortest path between control and target
        path = self.find_shortest_path(control_pos, target_pos)
        
        # Generate swaps to move target qubit towards control
        forward_swaps = []
        current_target_pos = target_pos
        
        # Move target qubit step by step towards control
        for i in range(len(path) - 2, 0, -1):  # Move from target towards control
            swap_pos = path[i]
            if current_target_pos != swap_pos:
                forward_swaps.append((current_target_pos, swap_pos))
                # Update qubit mappings
                self.update_mapping_after_swap(current_target_pos, swap_pos)
                current_target_pos = swap_pos
        
        final_control_pos = self.logical_to_physical[logical_control]
        final_target_pos = self.logical_to_physical[logical_target]
        
        # Generate reverse swaps (in reverse order)
        reverse_swaps = forward_swaps[::-1]

        # Restore original mapping after generating swaps
        self.reset_qubit_mapping()
        
        return forward_swaps, reverse_swaps, final_control_pos, final_target_pos
    
    def update_mapping_after_swap(self, 
                                  qubit1:int, 
                                  qubit2:int)->None:
        """
        Update logical-physical mapping after a SWAP operation.
        
        Parameters
        ----------
        qubit1 : int
            Physical position of the first qubit in the SWAP.
        qubit2 : int
            Physical position of the second qubit in the SWAP.
        """
        # Get logical qubits at these physical positions
        logical1 = self.physical_to_logical[qubit1]
        logical2 = self.physical_to_logical[qubit2]
        
        # Swap the mappings
        self.logical_to_physical[logical1] = qubit2
        self.logical_to_physical[logical2] = qubit1
        self.physical_to_logical[qubit1] = logical2
        self.physical_to_logical[qubit2] = logical1

    def get_qubit_mapping(self) -> dict:
        """
        Returns the current logical to physical qubit mapping.
        
        Returns
        -------
        dict
            Mapping from logical to physical qubits.
        """
        return self.logical_to_physical.copy()

    def reset_qubit_mapping(self):
        """
        Resets the qubit mapping to the initial state.
        """
        self.logical_to_physical = {i: i for i in range(self.num_qubits)}
        self.physical_to_logical = {i: i for i in range(self.num_qubits)}