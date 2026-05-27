"""Simulator for creator-user interactions in recommendation platforms."""

import numpy as np
from typing import Dict, Tuple, List
from dataclasses import dataclass
import config as cfg


@dataclass
class CreatorState:
    """State of a single creator."""
    position: np.ndarray  # d-dimensional embedding
    utility: float  # Current utility under platform weights
    type: str = "local_search"  # "local_search", "gradient_following", or "noisy"


@dataclass
class UserGroup:
    """State of a user group."""
    centroid: np.ndarray  # d-dimensional group centroid
    population: float  # Group size/population


class Simulator:
    """
    Simulates strategic creator-user interactions given platform intervention weights.
    
    Creators optimize their position via local search, reaching a local Nash equilibrium
    each epoch. The platform intervenes via per-user-group weights that reshape creator utilities.
    """
    
    def __init__(
        self,
        num_creators: int = cfg.NUM_CREATORS,
        num_groups: int = cfg.NUM_USER_GROUPS,
        embedding_dim: int = cfg.EMBEDDING_DIM,
        creator_types: Dict[str, float] = None,
        allow_viability: bool = False,
    ):
        """
        Initialize the simulator.
        
        Args:
            num_creators: Number of creators in the system
            num_groups: Number of user groups
            embedding_dim: Dimension of the embedding space
            creator_types: Dict mapping creator types to proportions (must sum to 1)
            allow_viability: Whether to enforce viability thresholds (stretch)
        """
        self.num_creators = num_creators
        self.num_groups = num_groups
        self.embedding_dim = embedding_dim
        self.allow_viability = allow_viability
        
        if creator_types is None:
            creator_types = {"local_search": 1.0}
        
        self.creator_types = creator_types
        
        # Initialize user groups with random centroids and populations
        self.user_groups: List[UserGroup] = []
        for _ in range(num_groups):
            centroid = np.random.randn(embedding_dim) * 2  # Scaled random centroids
            population = np.random.exponential(scale=1.0) + 0.1  # Heavy-tailed populations
            self.user_groups.append(UserGroup(centroid=centroid, population=population))
        
        # Normalize populations to sum to 1 for probability interpretation
        total_pop = sum(ug.population for ug in self.user_groups)
        for ug in self.user_groups:
            ug.population /= total_pop
        
        # Initialize creators at random positions
        self.creators: List[CreatorState] = []
        creator_type_list = []
        for ct_name, ct_prop in creator_types.items():
            n_ct = int(ct_prop * num_creators)
            creator_type_list.extend([ct_name] * n_ct)
        # Handle rounding
        while len(creator_type_list) < num_creators:
            creator_type_list.append(list(creator_types.keys())[0])
        creator_type_list = creator_type_list[:num_creators]
        np.random.shuffle(creator_type_list)
        
        for ct in creator_type_list:
            position = np.random.randn(embedding_dim) * 2
            self.creators.append(CreatorState(position=position, utility=0.0, type=ct))
        
        # Current platform weights (initialized to uniform)
        self.weights = np.ones(num_groups) / num_groups
        
        # History for analysis
        self.epoch = 0
        self.utility_history: List[np.ndarray] = []
        self.position_history: List[np.ndarray] = []
    
    def _compute_relevance(self, creator_pos: np.ndarray, group_centroid: np.ndarray) -> float:
        """
        Compute relevance score normalized to [0, 1].

        We map squared distance to a similarity in (0, 1] with the transform
        σ(s, x) = 1 / (1 + ||s - x||^2), so σ=1 when distance=0 and approaches 0
        as distance grows.
        """
        d2 = np.sum((creator_pos - group_centroid) ** 2)
        return 1.0 / (1.0 + d2)
    
    def _compute_matching_probabilities(self, creator_idx: int) -> np.ndarray:
        """
        Compute softmax-based matching probabilities for a creator across all groups.
        
        P_i,g = exp(σ_i,g) / Σ_j exp(σ_j,g)  (summed over creators, not groups)
        But here we compute per-creator matching to each group.
        
        Actually, the matching prob is: P_i,g = exp(σ_i,g) / Σ_j exp(σ_j,g)
        where sum is over all creators for a fixed group.
        """
        creator_pos = self.creators[creator_idx].position
        relevances = np.array(
            [self._compute_relevance(creator_pos, ug.centroid) for ug in self.user_groups]
        )
        
        # Numerically stable softmax
        relevances = relevances - np.max(relevances)
        exp_relevances = np.exp(relevances)
        return exp_relevances / np.sum(exp_relevances)
    
    def _compute_creator_utility(self, creator_idx: int) -> float:
        """
        Compute creator's utility under current weights and creator positions.
        
        u_i = Σ_g w_g * σ_i,g * P_i,g
        
        where P_i,g is the matching probability computed across all creators.
        """
        creator_pos = self.creators[creator_idx].position
        utility = 0.0
        
        for g, user_group in enumerate(self.user_groups):
            relevance = self._compute_relevance(creator_pos, user_group.centroid)
            
            # Compute matching probability (softmax over all creators)
            relevances_all = np.array(
                [self._compute_relevance(self.creators[i].position, user_group.centroid)
                 for i in range(self.num_creators)]
            )
            relevances_all = relevances_all - np.max(relevances_all)
            exp_relevances_all = np.exp(relevances_all)
            matching_prob = exp_relevances_all[creator_idx] / np.sum(exp_relevances_all)
            
            # Accumulate weighted utility
            utility += self.weights[g] * relevance * matching_prob
        
        return utility
    
    def _local_search_step(self, creator_idx: int) -> bool:
        """
        Execute one local-search step for a creator: sample perturbation, evaluate, commit if improving.
        
        Returns True if step was taken (utility improved).
        """
        old_utility = self.creators[creator_idx].utility
        
        # Sample random perturbation
        perturbation = np.random.randn(self.embedding_dim) * cfg.PERTURBATION_STDDEV
        self.creators[creator_idx].position += perturbation
        
        # Evaluate new utility
        new_utility = self._compute_creator_utility(creator_idx)
        
        # Commit only if utility strictly improves
        if new_utility > old_utility:
            self.creators[creator_idx].utility = new_utility
            return True
        else:
            # Revert perturbation
            self.creators[creator_idx].position -= perturbation
            return False
    
    def _gradient_following_step(self, creator_idx: int) -> bool:
        """
        Gradient-following creator: estimate gradient via perturbations and step in improving direction.
        (Stretch variant for robustness evaluation)
        """
        old_utility = self._compute_creator_utility(creator_idx)
        
        # Estimate gradient via finite differences (3 samples)
        num_samples = 3
        gradient = np.zeros(self.embedding_dim)
        
        for _ in range(num_samples):
            eps = 1e-3
            delta = np.random.randn(self.embedding_dim)
            delta = delta / np.linalg.norm(delta)
            
            # Forward difference
            self.creators[creator_idx].position += eps * delta
            utility_plus = self._compute_creator_utility(creator_idx)
            self.creators[creator_idx].position -= eps * delta
            
            # Backward difference
            self.creators[creator_idx].position -= eps * delta
            utility_minus = self._compute_creator_utility(creator_idx)
            self.creators[creator_idx].position += eps * delta
            
            gradient += ((utility_plus - utility_minus) / (2 * eps)) * delta
        
        gradient /= num_samples
        
        # Step in gradient direction
        step_size = 0.01
        self.creators[creator_idx].position += step_size * gradient
        
        new_utility = self._compute_creator_utility(creator_idx)
        if new_utility > old_utility:
            self.creators[creator_idx].utility = new_utility
            return True
        else:
            self.creators[creator_idx].position -= step_size * gradient
            return False
    
    def _noisy_step(self, creator_idx: int) -> bool:
        """
        Noisy creator: only weakly optimize, high rejection rate.
        """
        old_utility = self.creators[creator_idx].utility
        
        # Much larger perturbations, weaker threshold for acceptance
        perturbation = np.random.randn(self.embedding_dim) * cfg.PERTURBATION_STDDEV * 2
        self.creators[creator_idx].position += perturbation
        
        new_utility = self._compute_creator_utility(creator_idx)
        
        # Accept with high probability even if slightly worse (noisy)
        threshold = old_utility * 0.95  # Need only 95% improvement
        if new_utility > threshold:
            self.creators[creator_idx].utility = new_utility
            return True
        else:
            self.creators[creator_idx].position -= perturbation
            return False
    
    def reach_equilibrium(self, max_steps: int = cfg.LOCAL_SEARCH_STEPS) -> None:
        """
        Run the local-search dynamics for all creators until convergence to local Nash equilibrium.
        """
        improved_any = True
        step_count = 0
        
        while improved_any and step_count < max_steps:
            improved_any = False
            
            # Shuffle creator order for fairness
            creator_indices = list(range(self.num_creators))
            np.random.shuffle(creator_indices)
            
            for creator_idx in creator_indices:
                creator = self.creators[creator_idx]
                
                if creator.type == "local_search":
                    improved = self._local_search_step(creator_idx)
                elif creator.type == "gradient_following":
                    improved = self._gradient_following_step(creator_idx)
                elif creator.type == "noisy":
                    improved = self._noisy_step(creator_idx)
                else:
                    improved = self._local_search_step(creator_idx)
                
                improved_any = improved_any or improved
            
            step_count += 1
    
    def step(self, new_weights: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Execute one epoch:
        1. Update platform weights
        2. Run creators to local equilibrium
        3. Measure and return outcomes
        
        Args:
            new_weights: New per-group importance weights from the RL agent
            
        Returns:
            Dictionary with:
                - group_utilities: Average utility for each group (n_groups,)
                - creator_utilities: Utility of each creator (n_creators,)
                - creator_positions: Position of each creator (n_creators, embedding_dim)
        """
        # Update weights
        self.weights = new_weights / np.sum(new_weights)  # Normalize
        
        # Initialize creator utilities under new weights
        for i in range(self.num_creators):
            self.creators[i].utility = self._compute_creator_utility(i)
        
        # Run creators to equilibrium
        self.reach_equilibrium()
        
        # Compute group-wise outcomes
        group_utilities = np.zeros(self.num_groups)
        group_match_counts = np.zeros(self.num_groups)
        
        for creator_idx in range(self.num_creators):
            creator_pos = self.creators[creator_idx].position
            for g, user_group in enumerate(self.user_groups):
                relevance = self._compute_relevance(creator_pos, user_group.centroid)
                
                # Matching probability for this creator-group pair
                relevances_all = np.array(
                    [self._compute_relevance(self.creators[i].position, user_group.centroid)
                     for i in range(self.num_creators)]
                )
                relevances_all = relevances_all - np.max(relevances_all)
                exp_relevances_all = np.exp(relevances_all)
                matching_prob = exp_relevances_all[creator_idx] / np.sum(exp_relevances_all)
                
                # Utility for this group from this creator
                creator_contribution = relevance * matching_prob * user_group.population
                group_utilities[g] += creator_contribution
                group_match_counts[g] += matching_prob * user_group.population
        
        # Store history
        self.utility_history.append(group_utilities.copy())
        self.position_history.append(
            np.array([c.position.copy() for c in self.creators])
        )
        self.epoch += 1
        
        return {
            "group_utilities": group_utilities,
            "creator_utilities": np.array([c.utility for c in self.creators]),
            "creator_positions": np.array([c.position.copy() for c in self.creators]),
            "weights": self.weights.copy(),
        }
    
    def get_state_dict(self) -> Dict:
        """Return current simulator state for RL agent observation."""
        creator_positions = np.array([c.position.copy() for c in self.creators])
        creator_utilities = np.array([c.utility for c in self.creators])
        
        state_features = []
        
        # Feature: current weights
        if cfg.STATE_FEATURES["use_weight_vector"]:
            state_features.append(self.weights)
        
        # Feature: group utilities (averaged)
        if cfg.STATE_FEATURES["use_group_utilities"] and self.utility_history:
            state_features.append(self.utility_history[-1])
        else:
            state_features.append(np.zeros(self.num_groups))
        
        # Feature: group sizes
        if cfg.STATE_FEATURES["use_group_sizes"]:
            population_vec = np.array([ug.population for ug in self.user_groups])
            state_features.append(population_vec)
        
        # Feature: creator position histogram
        if cfg.STATE_FEATURES["use_creator_histogram"]:
            hist_bins = cfg.STATE_FEATURES["histogram_bins"]
            # Create histogram across all embedding dimensions
            position_flat = creator_positions.flatten()
            hist, _ = np.histogram(
                position_flat,
                bins=hist_bins,
                range=(-6, 6)  # Reasonable range for N(0,2)
            )
            state_features.append(hist / np.sum(hist))  # Normalize
        
        state = np.concatenate(state_features).astype(np.float32)
        return {"observation": state}
    
    def reset(self) -> Dict:
        """Reset simulator to initial random state."""
        __init__(self)
        return self.get_state_dict()


def create_environment(env_family: str = "standard") -> Simulator:
    """
    Factory function to create simulators with different environment distributions.
    
    Args:
        env_family: One of "standard", "heterogeneous_creators", 
                   "non_orthogonal_users", "non_stationary"
    """
    if env_family == "standard":
        # Original setup from Yao et al.: orthogonal users, homogeneous creators, stationary
        return Simulator(
            num_creators=cfg.NUM_CREATORS,
            num_groups=cfg.NUM_USER_GROUPS,
            embedding_dim=cfg.EMBEDDING_DIM,
            creator_types={"local_search": 1.0},
        )
    
    elif env_family == "heterogeneous_creators":
        # Mixed creator behaviors
        return Simulator(
            num_creators=cfg.NUM_CREATORS,
            num_groups=cfg.NUM_USER_GROUPS,
            embedding_dim=cfg.EMBEDDING_DIM,
            creator_types=cfg.HETEROGENEOUS_CREATOR_MIX,
        )
    
    elif env_family == "non_orthogonal_users":
        # Overlapping user clusters (harder to separate)
        sim = Simulator(
            num_creators=cfg.NUM_CREATORS,
            num_groups=cfg.NUM_USER_GROUPS,
            embedding_dim=cfg.EMBEDDING_DIM,
            creator_types={"local_search": 1.0},
        )
        # Make some user groups closer (overlapping)
        for i in range(cfg.NUM_USER_GROUPS // 2):
            if i + 1 < cfg.NUM_USER_GROUPS:
                sim.user_groups[i + 1].centroid = (
                    sim.user_groups[i].centroid + 
                    sim.user_groups[i + 1].centroid
                ) / 2
        return sim
    
    elif env_family == "non_stationary":
        # Non-stationary preferences will be handled at training time
        return Simulator(
            num_creators=cfg.NUM_CREATORS,
            num_groups=cfg.NUM_USER_GROUPS,
            embedding_dim=cfg.EMBEDDING_DIM,
            creator_types={"local_search": 1.0},
        )
    
    else:
        raise ValueError(f"Unknown environment family: {env_family}")
