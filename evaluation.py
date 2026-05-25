"""Evaluation utilities for comparing RL agent against baselines and across metrics."""

import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import config as cfg
from environment import CreatorOptimizationEnv
from baseline import YaoBaseline, AdaptiveYaoBaseline
from rewards import RewardComputer
import json


class EvaluationMetrics:
    """Computes and tracks evaluation metrics."""
    
    def __init__(self):
        """Initialize metrics tracker."""
        self.metrics = {
            "welfare": [],
            "fairness_gap": [],
            "spread": [],
            "min_utility": [],
            "max_utility": [],
        }
    
    def record(self, group_utilities: np.ndarray):
        """Record metrics for one epoch."""
        welfare = np.sum(group_utilities)
        fairness_gap = np.max(group_utilities) - np.min(group_utilities)
        spread = np.std(group_utilities)
        min_util = np.min(group_utilities)
        max_util = np.max(group_utilities)
        
        self.metrics["welfare"].append(welfare)
        self.metrics["fairness_gap"].append(fairness_gap)
        self.metrics["spread"].append(spread)
        self.metrics["min_utility"].append(min_util)
        self.metrics["max_utility"].append(max_util)
    
    def get_summary(self) -> Dict[str, float]:
        """Get summary statistics."""
        return {
            "avg_welfare": float(np.mean(self.metrics["welfare"])),
            "std_welfare": float(np.std(self.metrics["welfare"])),
            "final_welfare": float(self.metrics["welfare"][-1]),
            "avg_fairness_gap": float(np.mean(self.metrics["fairness_gap"])),
            "final_fairness_gap": float(self.metrics["fairness_gap"][-1]),
            "avg_spread": float(np.mean(self.metrics["spread"])),
            "convergence_rate": float(
                (self.metrics["welfare"][-1] - self.metrics["welfare"][0])
                / max(1, len(self.metrics["welfare"]) - 1)
            ),
        }
    
    def plot(self, title: str = "Training Metrics", save_path: str = None):
        """Plot metrics over time."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        axes[0, 0].plot(self.metrics["welfare"])
        axes[0, 0].set_title("Welfare Over Time")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Total Welfare")
        
        axes[0, 1].plot(self.metrics["fairness_gap"])
        axes[0, 1].set_title("Fairness Gap Over Time")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Fairness Gap")
        
        axes[1, 0].plot(self.metrics["spread"])
        axes[1, 0].set_title("Spread Over Time")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Standard Deviation")
        
        axes[1, 1].fill_between(
            range(len(self.metrics["welfare"])),
            self.metrics["min_utility"],
            self.metrics["max_utility"],
            alpha=0.3,
        )
        axes[1, 1].set_title("Min/Max Utility Range")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("Utility")
        
        fig.suptitle(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
        else:
            plt.show()


class ComparisonEvaluator:
    """Compare RL agent against closed-form baselines."""
    
    @staticmethod
    def evaluate_rl_agent(
        agent,
        agent_select_action_fn,
        env_family: str = "standard",
        reward_type: str = "R1",
        num_episodes: int = 1,
        num_steps: int = cfg.NUM_EPOCHS,
    ) -> Tuple[EvaluationMetrics, Dict]:
        """
        Evaluate RL agent on an environment.
        
        Returns:
            metrics: EvaluationMetrics with trajectory data
            final_state: Final ecosystem state
        """
        env = CreatorOptimizationEnv(
            env_family=env_family,
            reward_type=reward_type,
            max_steps=num_steps,
        )
        
        metrics = EvaluationMetrics()
        all_states = []
        
        for episode in range(num_episodes):
            state = env.reset()
            
            for step in range(num_steps):
                action = agent_select_action_fn(state, training=False)
                state, reward, done, info = env.step(action)
                
                metrics.record(info["group_utilities"])
                all_states.append(info.copy())
                
                if done:
                    break
        
        return metrics, all_states
    
    @staticmethod
    def evaluate_baseline(
        baseline,
        env_family: str = "standard",
        num_steps: int = cfg.NUM_EPOCHS,
    ) -> EvaluationMetrics:
        """
        Evaluate closed-form baseline on an environment.
        
        Returns:
            metrics: EvaluationMetrics with trajectory data
        """
        env = CreatorOptimizationEnv(
            env_family=env_family,
            reward_type="R1",  # Baseline uses welfare only
            max_steps=num_steps,
        )
        
        metrics = EvaluationMetrics()
        state = env.reset()
        
        for step in range(num_steps):
            # Get current group utilities to update baseline
            # Baseline needs ground truth outcomes, not predictions
            # So we run a step with no weights, get outcomes, then update
            
            # Actually, for fair comparison, baseline gets the same environment
            # and observes outcomes, then makes updates
            
            # Take minimal action (preserve weights)
            action = np.zeros(env.action_dim)
            state, reward, done, info = env.step(action)
            
            # Baseline observes outcomes and updates weights for next epoch
            group_utils = info["group_utilities"]
            metrics.record(group_utils)
            baseline.update(group_utils)
            
            if done:
                break
        
        return metrics
    
    @staticmethod
    def compare_on_environment(
        agent,
        agent_select_action_fn,
        baseline,
        env_family: str = "standard",
        num_steps: int = cfg.NUM_EPOCHS,
    ) -> Dict[str, Dict]:
        """
        Run side-by-side comparison of RL agent vs baseline on same environment.
        
        Returns:
            Dictionary with:
                - "rl": metrics from RL agent
                - "baseline": metrics from baseline
        """
        # Note: Can't truly do side-by-side with shared randomness due to
        # action differences changing evolutionary trajectories.
        # Instead, run each on identically-initialized fresh environments.
        
        rl_metrics, _ = ComparisonEvaluator.evaluate_rl_agent(
            agent, agent_select_action_fn, env_family, num_steps=num_steps
        )
        
        baseline.reset()
        baseline_metrics = ComparisonEvaluator.evaluate_baseline(
            baseline, env_family, num_steps=num_steps
        )
        
        return {
            "rl": rl_metrics.get_summary(),
            "baseline": baseline_metrics.get_summary(),
        }
    
    @staticmethod
    def comparison_report(
        comparison_results: Dict[str, Dict],
        save_path: str = None,
    ) -> str:
        """
        Generate readable comparison report.
        
        Returns:
            Formatted report string
        """
        report = "=" * 60 + "\n"
        report += "RL Agent vs Baseline Comparison Report\n"
        report += "=" * 60 + "\n\n"
        
        for env_family, results in comparison_results.items():
            report += f"\n{env_family.upper()}\n"
            report += "-" * 40 + "\n"
            
            rl_summary = results["rl"]
            baseline_summary = results["baseline"]
            
            for metric in ["avg_welfare", "avg_fairness_gap", "avg_spread"]:
                rl_val = rl_summary.get(metric, 0.0)
                baseline_val = baseline_summary.get(metric, 0.0)
                
                if metric == "avg_welfare":
                    diff = rl_val - baseline_val
                    pct_improvement = (diff / max(1e-6, baseline_val)) * 100
                    report += f"{metric:20s}: RL={rl_val:8.4f}, Baseline={baseline_val:8.4f}, Δ={diff:+7.4f} ({pct_improvement:+.1f}%)\n"
                else:
                    # Lower is better for fairness gaps and spread
                    diff = baseline_val - rl_val
                    pct_improvement = (diff / max(1e-6, baseline_val)) * 100 if baseline_val > 0 else 0
                    report += f"{metric:20s}: RL={rl_val:8.4f}, Baseline={baseline_val:8.4f}, Δ={diff:+7.4f} ({pct_improvement:+.1f}%)\n"
        
        report += "\n" + "=" * 60 + "\n"
        
        if save_path:
            with open(save_path, "w") as f:
                f.write(report)
        
        return report


def evaluate_reward_ablation(
    agent,
    agent_select_action_fn,
    env_family: str = "standard",
    num_steps: int = cfg.NUM_EPOCHS,
    reward_types: List[str] = ["R1", "R2", "R3", "R4"],
) -> Dict[str, Dict]:
    """
    Ablate reward formulations: visualize impact of different fairness objectives.
    
    Returns:
        Dictionary mapping reward_type -> metrics
    """
    results = {}
    
    for reward_type in reward_types:
        env = CreatorOptimizationEnv(
            env_family=env_family,
            reward_type=reward_type,
            max_steps=num_steps,
        )
        
        metrics = EvaluationMetrics()
        state = env.reset()
        
        for step in range(num_steps):
            action = agent_select_action_fn(state, training=False)
            state, reward, done, info = env.step(action)
            metrics.record(info["group_utilities"])
            
            if done:
                break
        
        results[reward_type] = metrics.get_summary()
    
    return results


def fairness_pareto_frontier(
    agent,
    agent_select_action_fn,
    lambdas: np.ndarray = np.linspace(0, 1, 11),
    env_family: str = "standard",
    num_steps: int = cfg.NUM_EPOCHS,
) -> Dict[str, List]:
    """
    Generate Pareto frontier of welfare vs fairness for R2/R3 by sweeping λ.
    
    Returns:
        Dictionary with:
            - "welfares": list of average welfares
            - "fairness_gaps": list of average fairness gaps
            - "spreads": list of average spreads
    """
    welfares = []
    fairness_gaps = []
    spreads = []
    
    for lam in lambdas:
        env = CreatorOptimizationEnv(
            env_family=env_family,
            reward_type="R2",
            fairness_lambda=lam,
            max_steps=num_steps,
        )
        
        metrics = EvaluationMetrics()
        state = env.reset()
        
        for step in range(num_steps):
            action = agent_select_action_fn(state, training=False)
            state, reward, done, info = env.step(action)
            metrics.record(info["group_utilities"])
            
            if done:
                break
        
        summary = metrics.get_summary()
        welfares.append(summary["avg_welfare"])
        fairness_gaps.append(summary["avg_fairness_gap"])
        spreads.append(summary["avg_spread"])
    
    return {
        "lambdas": lambdas.tolist(),
        "welfares": welfares,
        "fairness_gaps": fairness_gaps,
        "spreads": spreads,
    }
