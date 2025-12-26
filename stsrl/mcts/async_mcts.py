"""
Async/Concurrent MCTS implementation using asyncio for parallel tree search.

Provides better scalability than threading for I/O-bound operations and
more efficient parallelization through cooperative multitasking.
"""

import asyncio
import logging
import time
from typing import List, Optional, Tuple, Any, Dict
from dataclasses import dataclass

import numpy as np
import torch

import stsrl.slaythespire as sts
from stsrl.mcts.alpha_zero_mcts import (
    Node, MinMaxStats, MCTSStatistics, MCTSConfig, AlphaZeroMCTS
)
from stsrl.game_encoding import StsEncodings

logger = logging.getLogger(__name__)


class AsyncMCTSSimulator:
    """Async MCTS simulator with concurrent simulations."""
    
    def __init__(self, mcts: AlphaZeroMCTS, max_concurrent_sims: int = 8):
        """Initialize async MCTS simulator.
        
        Args:
            mcts: Base MCTS instance
            max_concurrent_sims: Maximum concurrent simulations
        """
        self.mcts = mcts
        self.max_concurrent_sims = max_concurrent_sims
        self.semaphore = asyncio.Semaphore(max_concurrent_sims)
        self.network_inference_queue: asyncio.Queue = asyncio.Queue()
        self.batch_size = 32
    
    async def run_simulations(self,
                             state: sts.BattleContext,
                             num_simulations: int) -> Tuple[np.ndarray, Node]:
        """Run MCTS simulations asynchronously.
        
        Args:
            state: Battle context
            num_simulations: Number of simulations to run
        
        Returns:
            Tuple of (policy_vector, root_node)
        """
        # Setup root
        self.mcts.root_state = sts.BattleContext(state)
        self.mcts.root = Node(is_chance=False)
        self.mcts.root.depth = 0
        self.mcts.statistics = MCTSStatistics()
        self.mcts.min_max_stats = MinMaxStats()
        
        if self.mcts._is_terminal(self.mcts.root_state):
            return self.mcts._get_policy_vector(self.mcts.root), self.mcts.root
        
        # Initialize root
        self.mcts._initialize_node(self.mcts.root, self.mcts.root_state)
        
        # Start batch inference task
        batch_task = asyncio.create_task(self._batch_inference_worker())
        
        # Run simulations concurrently
        simulation_tasks = [
            self._run_simulation_async(i)
            for i in range(num_simulations)
        ]
        
        await asyncio.gather(*simulation_tasks)
        
        # Stop batch inference worker
        await self.network_inference_queue.put(None)
        await batch_task
        
        return self.mcts._get_policy_vector(self.mcts.root), self.mcts.root
    
    async def _run_simulation_async(self, sim_idx: int):
        """Run a single MCTS simulation asynchronously."""
        async with self.semaphore:
            # Clone state
            sim_state = sts.BattleContext(self.mcts.root_state)
            sim_path = [self.mcts.root]
            action_path = []
            
            node = self.mcts.root
            depth = 0
            
            # Selection and expansion
            while not self.mcts._is_terminal(sim_state) and node.is_expanded():
                legal_actions = sim_state.get_available_actions()
                if not legal_actions:
                    break
                
                # PUCT selection
                action = self.mcts._select_action_puct(node, sim_state)
                if action is None:
                    break
                
                # Execute action
                sim_state.execute(action)
                action_path.append(action)
                depth += 1
                
                # Get or create child node
                if action not in node.children:
                    node.children[action] = Node(is_chance=False)
                    node.children[action].depth = depth
                
                node = node.children[action]
                sim_path.append(node)
            
            # Leaf evaluation
            if not node.is_expanded() and not self.mcts._is_terminal(sim_state):
                # Queue for batch inference
                await self.network_inference_queue.put({
                    'node': node,
                    'state': sim_state,
                    'sim_path': sim_path
                })
            else:
                # Terminal or already expanded
                if self.mcts._is_terminal(sim_state):
                    value = self.mcts._get_terminal_value(sim_state)
                else:
                    value = node.value_prior if node.value_prior is not None else 0.0
                
                # Backup
                await self._backup_async(sim_path, value)
    
    async def _batch_inference_worker(self):
        """Worker that batches network inferences."""
        pending_items = []
        timeout = 0.1  # Wait up to 100ms to batch
        
        while True:
            try:
                # Try to get items with timeout
                try:
                    item = await asyncio.wait_for(
                        self.network_inference_queue.get(),
                        timeout=timeout
                    )
                except asyncio.TimeoutError:
                    item = None
                
                if item is None:
                    # Sentinel - process remaining and stop
                    if pending_items:
                        await self._process_batch(pending_items)
                    break
                
                pending_items.append(item)
                
                # Process batch when full
                if len(pending_items) >= self.batch_size:
                    await self._process_batch(pending_items)
                    pending_items = []
                
                # Also process if we've waited long enough
                await asyncio.sleep(0)
            
            except Exception as e:
                logger.error(f"Batch inference worker error: {e}", exc_info=True)
    
    async def _process_batch(self, items: List[Dict]):
        """Process a batch of inference requests.
        
        Args:
            items: List of items with 'node', 'state', 'sim_path'
        """
        if not items:
            return
        
        # Extract states
        states = [item['state'] for item in items]
        
        # Get observations
        with torch.no_grad():
            obs_list = []
            for state in states:
                try:
                    gc = sts.GameContext()
                    obs = StsEncodings.encode_battle(gc, state)
                    if isinstance(obs, list):
                        obs = np.array(obs, dtype=np.float32)
                    obs_list.append(obs)
                except Exception as e:
                    logger.warning(f"Failed to encode state: {e}")
                    obs_list.append(np.zeros(256))  # Fallback
            
            # Stack and infer
            try:
                obs_batch = np.stack(obs_list)
                obs_tensor = torch.FloatTensor(obs_batch).to(self.mcts.value_network.device)
                
                policies, values = self.mcts.value_network(obs_tensor)
                
                # Process results
                for i, item in enumerate(items):
                    node = item['node']
                    sim_state = item['state']
                    sim_path = item['sim_path']
                    
                    policy = policies[i].cpu().numpy()
                    value = float(values[i].cpu().item())
                    
                    # Apply legal action mask
                    legal_actions = sim_state.get_available_actions()
                    legal_mask = np.zeros(StsEncodings.encodingInstance.battle_action_space_size)
                    for action in legal_actions:
                        try:
                            action_idx = StsEncodings.encode_battle_action(action)
                            if action_idx < len(legal_mask):
                                legal_mask[action_idx] = 1.0
                        except:
                            pass
                    
                    # Mask and normalize
                    policy = policy * legal_mask
                    policy_sum = policy.sum()
                    if policy_sum > 0:
                        policy = policy / policy_sum
                    else:
                        policy = legal_mask / (legal_mask.sum() + 1e-8)
                    
                    node.policy_prior = policy
                    node.value_prior = float(np.clip(value, -1.0, 1.0))
                    
                    # Backup
                    asyncio.create_task(self._backup_async(sim_path, value))
            
            except Exception as e:
                logger.error(f"Batch inference failed: {e}", exc_info=True)
    
    async def _backup_async(self, path: List[Node], value: float):
        """Backup value through path asynchronously."""
        # Normalize value
        self.mcts.min_max_stats.update(value)
        normalized_value = self.mcts.min_max_stats.normalize(value)
        
        # Backup through path
        for node in reversed(path):
            node.increment_visit(normalized_value)
        
        # Allow other tasks to run
        await asyncio.sleep(0)


class AsyncAlphaZeroMCTS(AlphaZeroMCTS):
    """AlphaZero MCTS with async support."""
    
    def __init__(self, network, config: MCTSConfig, max_concurrent_sims: int = 8):
        """Initialize async MCTS.
        
        Args:
            network: Neural network
            config: MCTS configuration
            max_concurrent_sims: Maximum concurrent simulations
        """
        super().__init__(network, config)
        self.async_simulator = AsyncMCTSSimulator(self, max_concurrent_sims)
    
    async def search_async(self,
                          battle_context: sts.BattleContext,
                          num_simulations: int = None) -> Tuple[np.ndarray, Node]:
        """Run MCTS search asynchronously.
        
        Args:
            battle_context: Current battle context
            num_simulations: Number of simulations
        
        Returns:
            Tuple of (policy_vector, root_node)
        """
        num_simulations = num_simulations or self.config.num_simulations
        
        return await self.async_simulator.run_simulations(
            battle_context,
            num_simulations
        )


def create_async_event_loop(max_concurrent: int = 8):
    """Create and configure event loop for MCTS.
    
    Args:
        max_concurrent: Maximum concurrent operations
    
    Returns:
        Event loop configured for MCTS
    """
    # Use ThreadPoolExecutor for CPU-bound operations
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    return loop


async def run_multiple_searches_async(mcts: AsyncAlphaZeroMCTS,
                                      states: List[sts.BattleContext],
                                      num_simulations: int) -> List[Tuple[np.ndarray, Node]]:
    """Run multiple MCTS searches concurrently.
    
    Args:
        mcts: Async MCTS instance
        states: List of battle states
        num_simulations: Simulations per search
    
    Returns:
        List of (policy, root) pairs
    """
    tasks = [
        mcts.search_async(state, num_simulations)
        for state in states
    ]
    
    return await asyncio.gather(*tasks)
