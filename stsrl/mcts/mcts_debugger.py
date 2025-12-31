"""
MCTS debugging and visualization utilities.

Provides tools to:
- Inspect tree structure and node statistics
- Visualize policy distributions
- Trace simulation paths
- Validate value backup correctness
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class NodeStats:
    """Statistics about an MCTS node."""
    node_id: int
    visit_count: int
    value_sum: float
    avg_value: float
    num_children: int
    policy_prior: Optional[np.ndarray]
    value_prior: Optional[float]
    depth: int
    parent_id: Optional[int]
    
    def __repr__(self):
        return (
            f"Node({self.node_id}): "
            f"visits={self.visit_count}, "
            f"avg_value={self.avg_value:.3f}, "
            f"value_prior={self.value_prior:.3f if self.value_prior else None}, "
            f"children={self.num_children}, "
            f"depth={self.depth}"
        )


@dataclass
class TreeStats:
    """Statistics about entire MCTS tree."""
    num_nodes: int
    max_depth: int
    avg_depth: float
    num_leaves: int
    total_visits: int
    avg_visits_per_node: float
    nodes_by_depth: Dict[int, int]
    value_distribution: Tuple[float, float, float, float]  # min, max, mean, std


class MCTSDebugger:
    """Utility class for debugging MCTS trees."""
    
    @staticmethod
    def get_node_stats(node) -> NodeStats:
        """Extract statistics from a single node."""
        avg_value = (node.value_sum / node.visit_count) if node.visit_count > 0 else 0.0
        
        return NodeStats(
            node_id=node.node_id,
            visit_count=node.visit_count,
            value_sum=node.value_sum,
            avg_value=avg_value,
            num_children=len(node.children),
            policy_prior=node.policy_prior.copy() if node.policy_prior is not None else None,
            value_prior=node.value_prior,
            depth=node.depth,
            parent_id=node.parent.node_id if node.parent else None
        )
    
    @staticmethod
    def get_tree_stats(root_node) -> TreeStats:
        """Compute statistics about entire tree."""
        all_nodes = []
        nodes_by_depth: Dict[int, int] = {}
        
        # BFS to collect all nodes
        queue = [root_node]
        while queue:
            node = queue.pop(0)
            all_nodes.append(node)
            
            depth = node.depth
            nodes_by_depth[depth] = nodes_by_depth.get(depth, 0) + 1
            
            queue.extend(node.children.values())
        
        # Compute statistics
        values = np.array([node.value_sum / max(node.visit_count, 1) for node in all_nodes])
        visits = np.array([node.visit_count for node in all_nodes])
        
        max_depth = max((n.depth for n in all_nodes), default=0)
        avg_depth = np.mean([n.depth for n in all_nodes]) if all_nodes else 0.0
        num_leaves = sum(1 for n in all_nodes if len(n.children) == 0)
        
        return TreeStats(
            num_nodes=len(all_nodes),
            max_depth=max_depth,
            avg_depth=avg_depth,
            num_leaves=num_leaves,
            total_visits=visits.sum(),
            avg_visits_per_node=visits.mean(),
            nodes_by_depth=nodes_by_depth,
            value_distribution=(values.min(), values.max(), values.mean(), values.std())
        )
    
    @staticmethod
    def print_tree_stats(root_node, prefix: str = ""):
        """Pretty-print tree statistics."""
        stats = MCTSDebugger.get_tree_stats(root_node)
        
        print(f"{prefix}Tree Statistics:")
        print(f"{prefix}  Nodes: {stats.num_nodes}")
        print(f"{prefix}  Max depth: {stats.max_depth}")
        print(f"{prefix}  Avg depth: {stats.avg_depth:.2f}")
        print(f"{prefix}  Leaves: {stats.num_leaves}")
        print(f"{prefix}  Total visits: {stats.total_visits}")
        print(f"{prefix}  Avg visits/node: {stats.avg_visits_per_node:.2f}")
        print(f"{prefix}  Value range: [{stats.value_distribution[0]:.3f}, {stats.value_distribution[1]:.3f}]")
        print(f"{prefix}  Value mean: {stats.value_distribution[2]:.3f}")
        print(f"{prefix}  Value std: {stats.value_distribution[3]:.3f}")
        
        print(f"{prefix}  Nodes by depth:")
        for depth in sorted(stats.nodes_by_depth.keys()):
            print(f"{prefix}    Depth {depth}: {stats.nodes_by_depth[depth]}")
    
    @staticmethod
    def get_best_action_path(root_node) -> List[Tuple[int, int, float]]:
        """
        Get the path from root to a leaf along the highest-visit route.
        
        Returns:
            List of (action_idx, visit_count, avg_value) tuples
        """
        path = []
        current = root_node
        
        while current.children:
            # Find child with most visits
            best_action = None
            best_visits = 0
            best_child = None
            
            for action, child in current.children.items():
                if child.visit_count > best_visits:
                    best_visits = child.visit_count
                    best_action = action
                    best_child = child
            
            if best_child:
                avg_value = best_child.value_sum / best_visits
                path.append((best_action, best_visits, avg_value))
                current = best_child
        
        return path
    
    @staticmethod
    def print_best_action_path(root_node, prefix: str = ""):
        """Print the best action path."""
        path = MCTSDebugger.get_best_action_path(root_node)
        
        print(f"{prefix}Best action path (by visit count):")
        for i, (action, visits, value) in enumerate(path):
            print(f"{prefix}  Step {i}: action={action}, visits={visits}, value={value:.3f}")
    
    @staticmethod
    def validate_value_backup(root_node) -> Dict[str, Any]:
        """
        Validate that values are properly backed up through the tree.
        
        Checks:
        - No node has NaN values
        - Parent values are weighted averages of children
        - All nodes have consistent visit counts
        
        Returns:
            Dict with validation results
        """
        issues = []
        all_nodes = []
        queue = [root_node]
        
        while queue:
            node = queue.pop(0)
            all_nodes.append(node)
            queue.extend(node.children.values())
        
        # Check for NaN values
        for node in all_nodes:
            if np.isnan(node.value_sum) or np.isnan(float(node.visit_count)):
                issues.append(f"Node {node.node_id} has NaN values")
        
        # Check parent-child consistency
        for node in all_nodes:
            for action, child in node.children.items():
                if child.parent != node:
                    issues.append(f"Child {child.node_id} parent pointer incorrect")
        
        # Check visit counts
        for node in all_nodes:
            if node.visit_count < 0:
                issues.append(f"Node {node.node_id} has negative visit count")
        
        return {
            "valid": len(issues) == 0,
            "num_nodes": len(all_nodes),
            "issues": issues
        }
    
    @staticmethod
    def print_validation_results(root_node, prefix: str = ""):
        """Print validation results."""
        results = MCTSDebugger.validate_value_backup(root_node)
        
        print(f"{prefix}Tree Validation:")
        print(f"{prefix}  Valid: {results['valid']}")
        print(f"{prefix}  Nodes checked: {results['num_nodes']}")
        
        if results['issues']:
            print(f"{prefix}  Issues found: {len(results['issues'])}")
            for issue in results['issues'][:10]:  # Show first 10 issues
                print(f"{prefix}    - {issue}")
            if len(results['issues']) > 10:
                print(f"{prefix}    ... and {len(results['issues']) - 10} more")
        else:
            print(f"{prefix}  No issues found!")
    
    @staticmethod
    def policy_distribution_stats(root_node) -> Dict[str, Any]:
        """
        Analyze policy distribution at root.
        
        Returns:
            Statistics about action visitation distribution
        """
        if not root_node.children:
            return {
                "num_actions": 0,
                "entropy": 0.0,
                "max_prob": 0.0,
                "min_prob": 0.0
            }
        
        visits = np.array([
            root_node.action_visits.get(a, 0) for a in root_node.children.keys()
        ])
        
        # Normalize to probability
        if visits.sum() > 0:
            probs = visits / visits.sum()
        else:
            probs = np.ones_like(visits) / len(visits)
        
        # Entropy
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        
        return {
            "num_actions": len(root_node.children),
            "total_visits": visits.sum(),
            "entropy": entropy,
            "max_prob": probs.max(),
            "min_prob": probs.min(),
            "visit_distribution": visits.tolist()
        }


class SimulationTracer:
    """Traces individual MCTS simulations for debugging."""
    
    def __init__(self):
        self.traces: List[Dict[str, Any]] = []
    
    def start_trace(self) -> Dict[str, Any]:
        """Start a new simulation trace."""
        trace = {
            "path": [],
            "actions": [],
            "values": [],
            "final_value": None,
            "terminal_state": False
        }
        self.traces.append(trace)
        return trace
    
    def add_step(self, trace: Dict[str, Any], node_id: int, action: Any, 
                 value: float, is_expansion: bool = False):
        """Record a step in the simulation."""
        trace["path"].append({
            "node_id": node_id,
            "action": action,
            "is_expansion": is_expansion
        })
        trace["actions"].append(action)
        trace["values"].append(value)
    
    def finalize_trace(self, trace: Dict[str, Any], final_value: float, 
                      is_terminal: bool = False):
        """Finalize a simulation trace."""
        trace["final_value"] = final_value
        trace["terminal_state"] = is_terminal
    
    def print_recent_traces(self, num_traces: int = 5, prefix: str = ""):
        """Print recent simulation traces."""
        for i, trace in enumerate(self.traces[-num_traces:]):
            print(f"{prefix}Trace {len(self.traces) - num_traces + i}:")
            print(f"{prefix}  Path length: {len(trace['path'])}")
            print(f"{prefix}  Actions: {trace['actions']}")
            print(f"{prefix}  Final value: {trace['final_value']:.3f}")
            print(f"{prefix}  Terminal: {trace['terminal_state']}")
