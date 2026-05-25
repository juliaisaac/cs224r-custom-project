"""Stretch Extension: Provider-side viability dynamics from Mladenov et al."""

import numpy as np
from typing import Dict, Tuple
import config as cfg
from simulator import Simulator


class ViabilitySimulator(Simulator):
    """
    Extended simulator with creator viability thresholds.
    
    Inspired by Mladenov et al. (ICML 2020): creators with utility below
    threshold τ are removed from the platform. The agent receives a bonus
    for keeping creators viable, incentivizing ecosystem diversity.
    """
    
    def __init__(
        self,
        num_creators: int = cfg.NUM_CREATORS,
        num_groups: int = cfg.NUM_USER_GROUPS,
        embedding_dim: int = cfg.EMBEDDING_DIM,
        creator_types: Dict[str, float] = None,
        viability_threshold: float = cfg.VIABILITY_THRESHOLD,
        survival_bonus: float = 1.0,
    ):
        """
        Initialize viability simulator.
        
        Args:
            num_creators: Initial number of creators
            num_groups: Number of user groups
            embedding_dim: Dimension of embedding space
            creator_types: Dictionary of creator type proportions
            viability_threshold: Minimum utility for survival (τ)
            survival_bonus: Reward multiplier for each survivor
        """
        super().__init__(
            num_creators=num_creators,
            num_groups=num_groups,
            embedding_dim=embedding_dim,
            creator_types=creator_types,
            allow_viability=True,
        )
        
        self.viability_threshold = viability_threshold
        self.survival_bonus = survival_bonus
        
        # Track creator turnover
        self.creators_exited = 0
        self.num_creators_alive = num_creators
    
    def _apply_viability_constraint(self) -> Tuple[int, int]:
        """
        Remove creators whose utility falls below viability threshold.
        
        Returns:
            (num_removed, num_remaining) tuple
        """
        before_count = len(self.creators)
        
        # Identify creators to keep
        creators_to_keep = []
        removed_count = 0
        
        for creator in self.creators:
            if creator.utility >= self.viability_threshold:
                creators_to_keep.append(creator)
            else:
                removed_count += 1
        
        self.creators = creators_to_keep
        self.creators_exited += removed_count
        self.num_creators_alive = len(self.creators)
        
        return removed_count, len(self.creators)
    
    def step(self, new_weights: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Execute one epoch with viability constraints.
        
        Args:
            new_weights: New platform weights
            
        Returns:
            Dictionary with outcomes and viability metrics
        """
        # Call parent step
        outcome = super().step(new_weights)
        
        # Apply viability constraint
        removed, remaining = self._apply_viability_constraint()
        
        # Add viability metrics to outcome
        outcome["creators_removed"] = removed
        outcome["creators_remaining"] = remaining
        outcome["creators_exited_total"] = self.creators_exited
        
        return outcome
    
    def reset(self) -> Dict:
        """Reset simulator, re-initializing creator population."""
        # Reinitialize creators
        self.__init__(
            num_creators=cfg.NUM_CREATORS,
            num_groups=self.num_groups,
            embedding_dim=self.embedding_dim,
            creator_types=self.creator_types,
            viability_threshold=self.viability_threshold,
            survival_bonus=self.survival_bonus,
        )
        return self.get_state_dict()


class ViabilityRewardComputer:
    """
    Reward computation with viability bonuses.
    
    Extends base rewards with bonus for keeping creators viable:
    R_viability = R_base + β · num_creators_alive
    """
    
    def __init__(
        self,
        reward_type: str = "R1",
        fairness_lambda: float = 0.1,
        survival_bonus: float = 1.0,
    ):
        """
        Initialize viability reward computer.
        
        Args:
            reward_type: Base reward type (R1, R2, R3, R4)
            fairness_lambda: Fairness penalty weight
            survival_bonus: Bonus per surviving creator
        """
        self.reward_type = reward_type
        self.fairness_lambda = fairness_lambda
        self.survival_bonus = survival_bonus
    
    def compute(self, outcome: Dict) -> float:
        """
        Compute reward with viability bonus.
        
        Args:
            outcome: Outcome dictionary from ViabilitySimulator.step()
            
        Returns:
            Scalar reward signal
        """
        # Base reward from group utilities
        group_utilities = outcome["group_utilities"]
        
        if self.reward_type == "R1":
            base_reward = np.sum(group_utilities)
        elif self.reward_type == "R2":
            welfare = np.sum(group_utilities)
            base_reward = welfare - self.fairness_lambda * np.std(group_utilities)
        elif self.reward_type == "R3":
            welfare = np.sum(group_utilities)
            max_regret = max(np.max(group_utilities) - np.min(group_utilities), 0.0)
            base_reward = welfare - self.fairness_lambda * max_regret
        elif self.reward_type == "R4":
            welfare = np.sum(group_utilities)
            spread_penalty = self.fairness_lambda * np.std(group_utilities)
            max_regret = max(np.max(group_utilities) - np.min(group_utilities), 0.0)
            worst_case_penalty = self.fairness_lambda * max_regret
            base_reward = welfare - spread_penalty - worst_case_penalty
        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")
        
        # viability bonus: rewarding diverse creator population
        creators_remaining = outcome.get("creators_remaining", 1)
        viability_bonus = self.survival_bonus * creators_remaining
        
        return base_reward + viability_bonus


class ViabilityEnvironment:
    """RL environment with viability constraints."""
    
    def __init__(
        self,
        reward_type: str = "R1",
        fairness_lambda: float = cfg.FAIRNESS_LAMBDA,
        survival_bonus: float = 5.0,  # Significant bonus for diversity
        max_steps: int = cfg.NUM_EPOCHS,
    ):
        """
        Initialize viability environment.
        
        Args:
            reward_type: Reward formulation
            fairness_lambda: Fairness penalty weight
            survival_bonus: Bonus per surviving creator
            max_steps: Maximum steps per episode
        """
        self.simulator = ViabilitySimulator(
            viability_threshold=cfg.VIABILITY_THRESHOLD,
            survival_bonus=survival_bonus,
        )
        self.reward_computer = ViabilityRewardComputer(
            reward_type=reward_type,
            fairness_lambda=fairness_lambda,
            survival_bonus=survival_bonus,
        )
        
        self.current_state = None
        self._init_state_dims()
        self.step_count = 0
        self.max_steps = max_steps
    
    def _init_state_dims(self):
        """Initialize state and action dimensions."""
        self.current_state = self.simulator.get_state_dict()["observation"]
        self.state_dim = len(self.current_state)
        self.action_dim = cfg.NUM_USER_GROUPS
    
    def reset(self):
        """Reset environment."""
        self.simulator = ViabilitySimulator(
            viability_threshold=cfg.VIABILITY_THRESHOLD,
            survival_bonus=self.reward_computer.survival_bonus,
        )
        self.current_state = self.simulator.get_state_dict()["observation"]
        self.step_count = 0
        return self.current_state.copy()
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one environment step with viability.
        
        Args:
            action: Weight adjustment action
            
        Returns:
            (observation, reward, done, info) tuple
        """
        old_weights = self.simulator.weights.copy()
        new_weights = old_weights * np.exp(action)
        
        outcome = self.simulator.step(new_weights)
        reward = self.reward_computer.compute(outcome)
        
        self.current_state = self.simulator.get_state_dict()["observation"]
        self.step_count += 1
        done = self.step_count >= self.max_steps
        
        info = {
            "group_utilities": outcome["group_utilities"],
            "welfare": float(np.sum(outcome["group_utilities"])),
            "fairness_gap": float(
                np.max(outcome["group_utilities"]) - np.min(outcome["group_utilities"])
            ),
            "creators_alive": outcome.get("creators_remaining", cfg.NUM_CREATORS),
            "creators_exited": outcome.get("creators_exited_total", 0),
            "weights": new_weights,
        }
        
        return self.current_state.copy(), reward, done, info


# Example: comparing viability-aware policies
def compare_viability_policies():
    """
    Compare RL agent with and without survival bonus.
    
    This demonstrates the stretch goal: agent learns to balance
    welfare maximization with creator diversity preservation.
    """
    import torch
    from rl_agent import PPOAgent
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Environment without viability considerations
    env_no_viability = ViabilityEnvironment(reward_type="R1", survival_bonus=0.0)
    
    # Environment with viability bonus
    env_with_viability = ViabilityEnvironment(reward_type="R1", survival_bonus=5.0)
    
    state_dim = env_no_viability.state_dim
    action_dim = env_no_viability.action_dim
    
    agent_no_viability = PPOAgent(state_dim, action_dim, device=device)
    agent_with_viability = PPOAgent(state_dim, action_dim, device=device)
    
    results = {
        "without_viability_bonus": {"creators_alive": [], "welfare": []},
        "with_viability_bonus": {"creators_alive": [], "welfare": []},
    }
    
    # Simulate both policies
    for agent, env, key in [
        (agent_no_viability, env_no_viability, "without_viability_bonus"),
        (agent_with_viability, env_with_viability, "with_viability_bonus"),
    ]:
        state = env.reset()
        
        for step in range(50):
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            
            results[key]["creators_alive"].append(info["creators_alive"])
            results[key]["welfare"].append(info["welfare"])
            
            if done:
                break
    
    return results
