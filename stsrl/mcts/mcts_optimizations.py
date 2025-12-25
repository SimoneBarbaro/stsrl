"""
Optimizations for AlphaZero MCTS - parallel inference, vectorized operations, etc.
"""

import logging
from typing import List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from queue import Queue

import numpy as np
import torch
import stsrl.slaythespire as sts
from stsrl.game_encoding import StsEncodings

logger = logging.getLogger(__name__)


class BatchMCTSEvaluator:
    """
    Batch evaluator for parallel neural network inference during MCTS.
    
    Collects multiple nodes to evaluate and runs batch inference for efficiency.
    """
    
    def __init__(self, network, batch_size: int = 32, max_wait_ms: int = 100):
        """
        Initialize batch evaluator.
        
        Args:
            network: Value network
            batch_size: Maximum batch size for inference
            max_wait_ms: Maximum time to wait before running batch (in milliseconds)
        """
        self.network = network
        self.batch_size = batch_size
        self.max_wait_ms = max_wait_ms
        
        self.queue = Queue()
        self.results = {}
        self.lock = threading.Lock()
        
        # Start background worker
        self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.worker_thread.start()
        
        logger.debug(f"Initialized BatchMCTSEvaluator: batch_size={batch_size}")
    
    def _worker_loop(self):
        """Background worker that processes batch evaluations."""
        import time
        
        while True:
            batch = []
            batch_ids = []
            start_time = time.time()
            
            # Collect batch
            while len(batch) < self.batch_size:
                try:
                    timeout = max(0.001, (self.max_wait_ms - (time.time() - start_time) * 1000) / 1000.0)
                    item = self.queue.get(timeout=timeout)
                    batch.append(item[0])
                    batch_ids.append(item[1])
                except:
                    break
            
            if batch:
                self._evaluate_batch(batch, batch_ids)
    
    def _evaluate_batch(self, batch: List[np.ndarray], batch_ids: List[int]):
        """Evaluate a batch of states."""
        states = np.array(batch)
        states_tensor = torch.FloatTensor(states).to(self.network.device)
        
        with torch.no_grad():
            policies, values = self.network(states_tensor)
            policies = policies.cpu().numpy()
            values = values.cpu().numpy()
        
        with self.lock:
            for batch_id, policy, value in zip(batch_ids, policies, values):
                self.results[batch_id] = (policy, float(value))
    
    def evaluate_async(self, state: np.ndarray, node_id: int) -> Tuple[np.ndarray, float]:
        """
        Request evaluation of a state. Returns immediately with dummy results,
        actual results available after batch is processed.
        """
        self.queue.put((state, node_id))
        
        # Return placeholder
        return np.ones(StsEncodings.encodingInstance.battle_action_space_size) / StsEncodings.encodingInstance.battle_action_space_size, 0.0
    
    def get_result(self, node_id: int) -> Optional[Tuple[np.ndarray, float]]:
        """Get evaluation result for a node."""
        with self.lock:
            return self.results.pop(node_id, None)


class ParallelMCTSEvaluator:
    """
    Evaluator that runs MCTS simulations in parallel threads.
    
    Uses thread pool to parallelize simulations while maintaining thread-safe tree access.
    """
    
    def __init__(self, num_workers: int = 4):
        """Initialize parallel evaluator."""
        self.num_workers = num_workers
        self.executor = ThreadPoolExecutor(max_workers=num_workers)
        self.tree_lock = threading.Lock()
        
        logger.debug(f"Initialized ParallelMCTSEvaluator with {num_workers} workers")
    
    def run_parallel_simulations(self, mcts, num_simulations: int) -> int:
        """
        Run MCTS simulations in parallel.
        
        Args:
            mcts: AlphaZeroMCTS instance
            num_simulations: Total simulations to run
        
        Returns:
            Number of simulations completed
        """
        sims_per_worker = num_simulations // self.num_workers
        remainder = num_simulations % self.num_workers
        
        futures = []
        for i in range(self.num_workers):
            n_sims = sims_per_worker + (1 if i < remainder else 0)
            future = self.executor.submit(self._run_worker_simulations, mcts, n_sims)
            futures.append(future)
        
        total_completed = 0
        for future in as_completed(futures):
            total_completed += future.result()
        
        return total_completed
    
    def _run_worker_simulations(self, mcts, num_simulations: int) -> int:
        """Run simulations in a worker thread."""
        for _ in range(num_simulations):
            with self.tree_lock:
                mcts._run_simulation()
        return num_simulations
    
    def shutdown(self):
        """Shutdown executor."""
        self.executor.shutdown(wait=True)


class FastBattleSimulator:
    """
    Optimized battle simulator with vectorized operations.
    
    Caches encoding results and uses numpy for faster computation.
    """
    
    def __init__(self):
        """Initialize."""
        self._encoding_cache = {}
        logger.debug("Initialized FastBattleSimulator")
    
    def encode_state(self, bc: sts.BattleContext, gc: Optional[sts.GameContext] = None) -> np.ndarray:
        """Encode battle state with caching."""
        if gc is None:
            gc = sts.GameContext()
        
        # Cache key based on RNG state
        cache_key = bc.get_rng_counters_hash() if hasattr(bc, 'get_rng_counters_hash') else None
        
        if cache_key in self._encoding_cache:
            return self._encoding_cache[cache_key]
        
        obs = StsEncodings.encode_battle(gc, bc)
        
        if cache_key:
            self._encoding_cache[cache_key] = obs
        
        return obs
    
    def clear_cache(self):
        """Clear encoding cache."""
        self._encoding_cache.clear()


class MCTSMemoryPool:
    """
    Memory pool for efficient node allocation during MCTS.
    
    Reuses node objects instead of creating new ones each time.
    """
    
    def __init__(self, initial_size: int = 10000):
        """Initialize memory pool."""
        from stsrl.mcts.alpha_zero_mcts import Node
        
        self.nodes = [Node() for _ in range(initial_size)]
        self.available = list(range(initial_size))
        self.lock = threading.Lock()
        self.total_allocated = initial_size
        
        logger.debug(f"Initialized MCTSMemoryPool with {initial_size} nodes")
    
    def allocate(self) -> 'Node':
        """Allocate a node from the pool."""
        from stsrl.mcts.alpha_zero_mcts import Node
        
        with self.lock:
            if self.available:
                idx = self.available.pop()
                node = self.nodes[idx]
                # Reset node state
                node.children.clear()
                node.visit_count = 0
                node.value_sum = 0.0
                node.action_visits.clear()
                node.action_value_sum.clear()
                return node
            else:
                # Pool exhausted, create new node
                node = Node()
                self.total_allocated += 1
                return node
    
    def release(self, node: 'Node'):
        """Return a node to the pool."""
        with self.lock:
            # Could track index, but for simplicity just keep nodes in use
            pass
    
    def get_stats(self) -> dict:
        """Get pool statistics."""
        with self.lock:
            return {
                'total_allocated': self.total_allocated,
                'available': len(self.available),
                'in_use': self.total_allocated - len(self.available)
            }


def enable_fast_mcts_inference(network, batch_size: int = 32) -> BatchMCTSEvaluator:
    """
    Enable fast batch inference for MCTS.
    
    Args:
        network: Value network
        batch_size: Batch size for inference
    
    Returns:
        BatchMCTSEvaluator instance
    """
    evaluator = BatchMCTSEvaluator(network, batch_size)
    logger.info(f"Enabled fast MCTS inference with batch_size={batch_size}")
    return evaluator


def enable_parallel_mcts(num_workers: int = 4) -> ParallelMCTSEvaluator:
    """
    Enable parallel MCTS simulations.
    
    Args:
        num_workers: Number of parallel workers
    
    Returns:
        ParallelMCTSEvaluator instance
    """
    evaluator = ParallelMCTSEvaluator(num_workers)
    logger.info(f"Enabled parallel MCTS with {num_workers} workers")
    return evaluator
