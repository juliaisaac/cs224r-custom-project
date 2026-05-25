"""Reward formulations for the RL agent."""

import numpy as np
from typing import Dict


class RewardComputer:
    """Computes rewards from simulator outcomes under different formulations."""
    
    def __init__(self, reward_type: str = "R1", fairness_lambda: float = 0.1):
        """
        Initialize reward computer.
        
        Args:
            reward_type: One of "R1", "R2", "R3", "R4"
                - R1: Welfare only (apples-to-apples with baseline)
                - R2: Welfare with spread penalty
                - R3: Welfare with worst-case (maxregret) penalty
                - R4: Welfare with both spread and worst-case penalties
            fairness_lambda: λ weight for fairness terms
        """
        self.reward_type = reward_type
        self.fairness_lambda = fairness_lambda
    
    def compute(self, outcome: Dict[str, np.ndarray]) -> float:
        """
        Compute reward from simulator outcome.
        
        Args:
            outcome: Dictionary from simulator.step() containing group_utilities, etc.
            
        Returns:
            Scalar reward signal
        """
        group_utilities = outcome["group_utilities"]
        
        if self.reward_type == "R1":
            return self._reward_r1(group_utilities)
        elif self.reward_type == "R2":
            return self._reward_r2(group_utilities)
        elif self.reward_type == "R3":
            return self._reward_r3(group_utilities)
        elif self.reward_type == "R4":
            return self._reward_r4(group_utilities)
        else:
            raise ValueError(f"Unknown reward type: {self.reward_type}")
    
    def _reward_r1(self, group_utilities: np.ndarray) -> float:
        """
        R1: Welfare only
        R = Σ_g ū_g
        """
        return np.sum(group_utilities)
    
    def _reward_r2(self, group_utilities: np.ndarray) -> float:
        """
        R2: Welfare with spread penalty
        R = Σ_g ū_g - λ * std(ū_1, ..., ū_G)
        
        Penalizes inequality of outcomes across groups.
        """
        welfare = np.sum(group_utilities)
        spread_penalty = self.fairness_lambda * np.std(group_utilities)
        return welfare - spread_penalty
    
    def _reward_r3(self, group_utilities: np.ndarray) -> float:
        """
        R3: Welfare with worst-case (MaxRegret) penalty
        R = Σ_g ū_g - λ * MaxRegret
        
        MaxRegret is the gap between worst-served group and hypothetical 
        policy tailored to that group (worst group utility).
        
        For simplicity, we approximate MaxRegret as the difference between
        the best and worst group utilities normalized by best.
        """
        welfare = np.sum(group_utilities)
        max_utility = np.max(group_utilities)
        min_utility = np.min(group_utilities)
        max_regret = max(max_utility - min_utility, 0.0)  # Avoid negative
        return welfare - self.fairness_lambda * max_regret
    
    def _reward_r4(self, group_utilities: np.ndarray) -> float:
        """
        R4: Welfare with both spread and worst-case penalties
        R = Σ_g ū_g - λ_1 * std(ū) - λ_2 * MaxRegret
        
        For simplicity, use same λ for both terms.
        """
        welfare = np.sum(group_utilities)
        spread_penalty = self.fairness_lambda * np.std(group_utilities)
        max_regret = max(np.max(group_utilities) - np.min(group_utilities), 0.0)
        worst_case_penalty = self.fairness_lambda * max_regret
        return welfare - spread_penalty - worst_case_penalty
    
    @staticmethod
    def get_fairness_metrics(group_utilities: np.ndarray) -> Dict[str, float]:
        """
        Compute standard fairness metrics for evaluation.
        
        Returns:
            Dictionary with:
                - welfare: Total welfare (sum of utilities)
                - fairness_gap: Difference between max and min group utility
                - spread: Standard deviation across groups
                - jain_index: Jain's fairness index
        """
        welfare = np.sum(group_utilities)
        fairness_gap = np.max(group_utilities) - np.min(group_utilities)
        spread = np.std(group_utilities)
        
        # Jain's fairness index (approaches 1 with perfect equality)
        n = len(group_utilities)
        jain = (np.sum(group_utilities) ** 2) / (n * np.sum(group_utilities ** 2))
        
        return {
            "welfare": float(welfare),
            "fairness_gap": float(fairness_gap),
            "spread": float(spread),
            "jain_index": float(jain),
            "min_utility": float(np.min(group_utilities)),
            "max_utility": float(np.max(group_utilities)),
        }


def sweep_reward_parameters(
    group_utilities: np.ndarray,
    lambdas: np.ndarray,
    reward_types: list = ["R2", "R3", "R4"]
) -> Dict[str, np.ndarray]:
    """
    Compute rewards across a range of fairness parameters to generate Pareto frontiers.
    
    Args:
        group_utilities: Outcome from one epoch
        lambdas: Array of λ values to sweep
        reward_types: Which reward formulations to sweep
        
    Returns:
        Dictionary mapping reward_type to array of rewards
    """
    results = {}
    
    for reward_type in reward_types:
        rewards = []
        for lam in lambdas:
            computer = RewardComputer(reward_type=reward_type, fairness_lambda=lam)
            reward = computer.compute({"group_utilities": group_utilities})
            rewards.append(reward)
        results[reward_type] = np.array(rewards)
    
    return results
