"""Baseline closed-form weight-update rule from Yao et al. (KDD 2024)."""

import numpy as np
from typing import Dict
import config as cfg


class YaoBaseline:
    """
    Closed-form multiplicative weight-update rule from Yao et al. (KDD 2024).
    
    The rule is derived under restrictive assumptions:
    - Orthogonal user basis
    - Infinitely many creators
    - Dot-product relevance
    
    Here we implement the hand-derived multiplicative update with clipping and
    hand-tuned learning rate schedule.
    """
    
    def __init__(
        self,
        num_groups: int = cfg.NUM_USER_GROUPS,
        learning_rate: float = cfg.BASELINE_LEARNING_RATE,
        clip_bounds: tuple = cfg.BASELINE_CLIP_BOUNDS,
    ):
        """
        Initialize baseline controller.
        
        Args:
            num_groups: Number of user groups
            learning_rate: Learning rate for multiplicative update
            clip_bounds: (min_clip, max_clip) for weight bounds
        """
        self.num_groups = num_groups
        self.learning_rate = learning_rate
        self.clip_bounds = clip_bounds
        self.weights = np.ones(num_groups) / num_groups
        self.epoch = 0
    
    def update(self, group_utilities: np.ndarray) -> np.ndarray:
        """
        Apply one update step using the closed-form rule.
        
        The multiplicative update rule (hand-derived in Yao et al.):
        w_g^new = w_g^old * exp(learning_rate * gradient_wrt_wg)
        
        Under the assumption that ∂L/∂w_g ∝ π_g * (π_g - π_bar),
        where π_g is the utility for group g and π_bar is average utility.
        
        We approximate the gradient as:
        ∂L/∂w_g ≈ (π_g - mean(π)) / mean(π) (normalized form)
        
        Args:
            group_utilities: Current utilities for each group (n_groups,)
            
        Returns:
            Updated weight vector
        """
        mean_utility = np.mean(group_utilities)
        
        # Compute gradient approximation (normalized)
        if mean_utility > 1e-8:
            gradient = (group_utilities - mean_utility) / mean_utility
        else:
            gradient = group_utilities - mean_utility
        
        # Apply multiplicative update: w_new = w_old * exp(lr * grad)
        self.weights = self.weights * np.exp(self.learning_rate * gradient)
        
        # Normalize to maintain sum-to-1
        self.weights = self.weights / np.sum(self.weights)
        
        # Apply hand-tuned clipping bounds
        self.weights = np.clip(self.weights, self.clip_bounds[0], self.clip_bounds[1])
        self.weights = self.weights / np.sum(self.weights)  # Re-normalize after clipping
        
        self.epoch += 1
        
        return self.weights.copy()
    
    def reset(self):
        """Reset to initial state."""
        self.weights = np.ones(self.num_groups) / self.num_groups
        self.epoch = 0
    
    def get_weights(self) -> np.ndarray:
        """Get current weights."""
        return self.weights.copy()


class AdaptiveYaoBaseline(YaoBaseline):
    """
    Extended baseline with learning-rate schedule (adaptation to environment).
    
    This adds a decaying learning rate schedule: lr(t) = lr_0 / sqrt(t+1)
    """
    
    def __init__(
        self,
        num_groups: int = cfg.NUM_USER_GROUPS,
        learning_rate: float = cfg.BASELINE_LEARNING_RATE,
        clip_bounds: tuple = cfg.BASELINE_CLIP_BOUNDS,
    ):
        super().__init__(num_groups, learning_rate, clip_bounds)
        self.base_learning_rate = learning_rate
    
    def update(self, group_utilities: np.ndarray) -> np.ndarray:
        """Apply update with decaying learning rate schedule."""
        # Decay learning rate over time
        adaptive_lr = self.base_learning_rate / np.sqrt(self.epoch + 1)
        
        mean_utility = np.mean(group_utilities)
        if mean_utility > 1e-8:
            gradient = (group_utilities - mean_utility) / mean_utility
        else:
            gradient = group_utilities - mean_utility
        
        # Apply multiplicative update with adaptive learning rate
        self.weights = self.weights * np.exp(adaptive_lr * gradient)
        self.weights = self.weights / np.sum(self.weights)
        
        # Clipping
        self.weights = np.clip(self.weights, self.clip_bounds[0], self.clip_bounds[1])
        self.weights = self.weights / np.sum(self.weights)
        
        self.epoch += 1
        
        return self.weights.copy()


def compare_baselines(
    group_utilities_history: list,
    num_groups: int = cfg.NUM_USER_GROUPS,
) -> Dict[str, np.ndarray]:
    """
    Compare different baseline variants on a sequence of utilities.
    
    Args:
        group_utilities_history: List of (n_groups,) arrays from each epoch
        num_groups: Number of groups
        
    Returns:
        Dictionary mapping baseline name to array of cumulative welfare over time
    """
    baselines = {
        "fixed_lr": YaoBaseline(num_groups, learning_rate=0.05),
        "adaptive_lr": AdaptiveYaoBaseline(num_groups, learning_rate=0.1),
        "high_lr": YaoBaseline(num_groups, learning_rate=0.2),
        "low_lr": YaoBaseline(num_groups, learning_rate=0.01),
    }
    
    results = {name: [] for name in baselines}
    
    for group_utils in group_utilities_history:
        for name, baseline in baselines.items():
            weights = baseline.update(group_utils)
            welfare = np.sum(group_utils)
            results[name].append(welfare)
    
    return {name: np.array(vals) for name, vals in results.items()}
