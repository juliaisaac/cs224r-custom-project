"""RL environment wrapper that integrates simulator and reward computation."""

import numpy as np
from typing import Dict, Tuple
import config as cfg
from simulator import Simulator, create_environment
from rewards import RewardComputer


class CreatorOptimizationEnv:
    """
    OpenAI Gym-like environment for training the RL agent.
    
    The agent controls platform weights that reshape creator utilities.
    At each step (epoch), the agent:
    1. Observes the current ecosystem state
    2. Selects weight adjustments
    3. Allows creators to reach local equilibrium
    4. Receives reward based on ecosystem outcomes
    5. Observes updated state
    """
    
    def __init__(
        self,
        env_family: str = "standard",
        reward_type: str = "R1",
        fairness_lambda: float = cfg.FAIRNESS_LAMBDA,
        max_steps: int = cfg.NUM_EPOCHS,
        allow_viability: bool = False,
    ):
        """
        Initialize environment.
        
        Args:
            env_family: Environment distribution variant
            reward_type: Reward formulation (R1, R2, R3, R4)
            fairness_lambda: Weight for fairness terms
            max_steps: Maximum steps per episode
            allow_viability: Whether to use viability thresholds
        """
        self.env_family = env_family
        self.reward_type = reward_type
        self.fairness_lambda = fairness_lambda
        self.max_steps = max_steps
        self.allow_viability = allow_viability
        
        self.simulator = create_environment(env_family)
        self.reward_computer = RewardComputer(reward_type, fairness_lambda)
        
        # Compute state/action dimensions from first observation
        self.current_state = None
        self._init_state_dims()
        
        self.step_count = 0
    
    def _init_state_dims(self):
        """Initialize state and action dimensions."""
        self.current_state = self.simulator.get_state_dict()["observation"]
        self.state_dim = len(self.current_state)
        self.action_dim = cfg.NUM_USER_GROUPS
    
    def reset(self) -> np.ndarray:
        """
        Reset environment to initial state.
        
        Returns:
            Initial observation
        """
        self.simulator = create_environment(self.env_family)
        self.current_state = self.simulator.get_state_dict()["observation"]
        self.step_count = 0
        return self.current_state.copy()
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute one environment step.
        
        Args:
            action: (action_dim,) control signal from RL agent
                   Raw action vector, will be converted to weights via w_new = w_old ⊙ exp(a)
            
        Returns:
            observation: Updated state observation
            reward: Scalar reward signal
            done: Whether episode is finished
            info: Diagnostic information
        """
        # Convert action to weights
        # w_new = w_old * exp(a) preserves multiplicative structure
        old_weights = self.simulator.weights.copy()

        multiplier = 1.0 + 0.1 * np.tanh(action)
        new_weights = old_weights * multiplier
        
        # And normalize
        new_weights = new_weights / (np.sum(new_weights) + 1e-8)
        
        # Step simulator
        outcome = self.simulator.step(new_weights)
        
        # Compute reward
        reward = self.reward_computer.compute(outcome)
        
        # Get new state
        self.current_state = self.simulator.get_state_dict()["observation"]
        
        # Check if done
        self.step_count += 1
        done = self.step_count >= self.max_steps
        
        # Collect diagnostics
        info = {
            "group_utilities": outcome["group_utilities"],
            "welfare": float(np.sum(outcome["group_utilities"])),
            "fairness_gap": float(
                np.max(outcome["group_utilities"]) - np.min(outcome["group_utilities"])
            ),
            "weights": new_weights,
        }
        
        return self.current_state.copy(), reward, done, info
    
    def get_baseline_action(self) -> np.ndarray:
        """
        Get action that would preserve current weights (no-op).
        
        Returns:
            Action vector (all zeros, since w_old * exp(0) = w_old)
        """
        return np.zeros(self.action_dim)
    
    def get_meta_info(self) -> Dict:
        """Return metadata about current environment state."""
        return {
            "epoch": self.simulator.epoch,
            "num_creators": self.simulator.num_creators,
            "num_groups": self.simulator.num_groups,
            "embedding_dim": self.simulator.embedding_dim,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
        }


class MultiEnvEvaluator:
    """
    Evaluator that tests agent on diverse environment families.
    """
    
    def __init__(self, agent, agent_select_action_fn):
        """
        Initialize evaluator.
        
        Args:
            agent: RL agent instance (with select_action method)
            agent_select_action_fn: Function to get action from agent (state) -> action
        """
        self.agent_select_action_fn = agent_select_action_fn
    
    def evaluate(
        self,
        env_families: list = ["standard", "heterogeneous_creators", "non_orthogonal_users"],
        episodes_per_env: int = cfg.EVAL_EPISODES_PER_ENV,
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate agent across environment families.
        
        Args:
            env_families: List of environment distribution variants
            episodes_per_env: Number of episodes to run per environment
            
        Returns:
            Dictionary mapping env_family -> metrics_dict with:
                - avg_welfare
                - avg_fairness_gap
                - avg_spread
                - convergence_steps
        """
        results = {}
        
        for env_family in env_families:
            env = CreatorOptimizationEnv(
                env_family=env_family,
                reward_type="R1",  # Evaluate fairly
                fairness_lambda=0.0,
            )
            
            episode_welfares = []
            episode_fairness_gaps = []
            episode_spreads = []
            
            for episode in range(episodes_per_env):
                state = env.reset()
                episode_welfare = 0.0
                episode_fairness = 0.0
                episode_spread = 0.0
                step_count = 0
                
                while True:
                    action = self.agent_select_action_fn(state, training=False)
                    state, reward, done, info = env.step(action)
                    
                    episode_welfare += info["welfare"]
                    episode_fairness += info["fairness_gap"]
                    episode_spread += info["group_utilities"].std()
                    step_count += 1
                    
                    if done:
                        break
                
                episode_welfares.append(episode_welfare / step_count)
                episode_fairness_gaps.append(episode_fairness / step_count)
                episode_spreads.append(episode_spread / step_count)
            
            results[env_family] = {
                "avg_welfare": float(np.mean(episode_welfares)),
                "std_welfare": float(np.std(episode_welfares)),
                "avg_fairness_gap": float(np.mean(episode_fairness_gaps)),
                "avg_spread": float(np.mean(episode_spreads)),
                "convergence_steps": float(np.mean([ep for ep in episode_welfares])),
            }
        
        return results
