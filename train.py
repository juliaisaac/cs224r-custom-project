"""Main training script for local development and evaluation."""

import numpy as np
import torch
import argparse
import json
import os
from pathlib import Path
from datetime import datetime
import config as cfg
from environment import CreatorOptimizationEnv, MultiEnvEvaluator
from rl_agent import PPOAgent
from baseline import YaoBaseline, AdaptiveYaoBaseline
from evaluation import ComparisonEvaluator, EvaluationMetrics, fairness_pareto_frontier
from simulator import create_environment


def train_ppo_agent(
    agent: PPOAgent,
    env_family: str = "standard",
    reward_type: str = "R1",
    fairness_lambda: float = cfg.FAIRNESS_LAMBDA,
    num_epochs: int = cfg.NUM_EPOCHS,
    save_dir: str = "./checkpoints",
    eval_frequency: int = 10,
) -> Dict:
    """
    Train PPO agent on a single environment.
    
    Args:
        agent: PPOAgent instance
        env_family: Environment distribution variant
        reward_type: Reward formulation
        fairness_lambda: Fairness penalty weight
        num_epochs: Number of training epochs
        save_dir: Directory to save checkpoints
        eval_frequency: Evaluate every N epochs
        
    Returns:
        Training statistics dictionary
    """
    os.makedirs(save_dir, exist_ok=True)
    
    env = CreatorOptimizationEnv(
        env_family=env_family,
        reward_type=reward_type,
        fairness_lambda=fairness_lambda,
        max_steps=num_epochs,
    )
    
    print(f"\nTraining PPO Agent")
    print(f"Environment: {env_family}")
    print(f"Reward Type: {reward_type}")
    print(f"State Dim: {env.state_dim}, Action Dim: {env.action_dim}")
    print(f"Training for {num_epochs} epochs\n")
    
    train_stats = {
        "episode_rewards": [],
        "episode_welfares": [],
        "episode_fairness_gaps": [],
        "eval_results": {},
    }
    
    state = env.reset()
    
    episode_states = []
    episode_actions = []
    episode_rewards = []
    episode_log_probs = []
    episode_values = []
    
    cumulative_reward = 0.0
    cumulative_welfare = 0.0
    cumulative_fairness_gap = 0.0
    
    for epoch in range(num_epochs):
        # Agent selects action
        action = agent.select_action(state, training=True)
        
        # Step environment
        next_state, reward, done, info = env.step(action)
        
        # Compute value estimate
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            value = agent.critic(state_tensor).item()
        
        # Compute log probability of action
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
            action_tensor = torch.FloatTensor(action).unsqueeze(0).to(agent.device)
            log_prob, _ = agent.actor.evaluate(state_tensor, action_tensor)
            log_prob = log_prob.item()
        
        # Store trajectory
        episode_states.append(state)
        episode_actions.append(action)
        episode_rewards.append(reward)
        episode_log_probs.append(log_prob)
        episode_values.append(value)
        
        cumulative_reward += reward
        cumulative_welfare += info["welfare"]
        cumulative_fairness_gap += info["fairness_gap"]
        
        state = next_state
        
        # Episode is done when we hit max steps
        if done:
            # Prepare batch for update
            states = np.array(episode_states)
            actions = np.array(episode_actions)
            rewards = np.array(episode_rewards)
            old_log_probs = np.array(episode_log_probs)
            values = np.array(episode_values)
            dones = np.zeros_like(rewards)
            dones[-1] = 1.0  # Last step is terminal
            
            # Compute advantages
            advantages, returns = agent.compute_advantages(rewards, values, dones)
            
            # Update agent
            agent.update(states, actions, old_log_probs, advantages, returns)
            
            # Record statistics
            train_stats["episode_rewards"].append(float(cumulative_reward))
            train_stats["episode_welfares"].append(float(cumulative_welfare / num_epochs))
            train_stats["episode_fairness_gaps"].append(float(cumulative_fairness_gap / num_epochs))
            
            print(
                f"Episode {len(train_stats['episode_rewards'])}: "
                f"Reward={cumulative_reward:.4f}, "
                f"Welfare={cumulative_welfare/num_epochs:.4f}, "
                f"FairnessGap={cumulative_fairness_gap/num_epochs:.4f}"
            )
            
            # Reset for next episode
            state = env.reset()
            episode_states = []
            episode_actions = []
            episode_rewards = []
            episode_log_probs = []
            episode_values = []
            cumulative_reward = 0.0
            cumulative_welfare = 0.0
            cumulative_fairness_gap = 0.0
        
        # Periodic evaluation
        if (epoch + 1) % eval_frequency == 0 and done:
            print(f"\n[Eval at epoch {epoch+1}]")
            metrics, _ = ComparisonEvaluator.evaluate_rl_agent(
                agent,
                agent.select_action,
                env_family=env_family,
                reward_type=reward_type,
                num_steps=50,
            )
            summary = metrics.get_summary()
            train_stats["eval_results"][epoch + 1] = summary
            print(f"Eval Welfare: {summary['avg_welfare']:.4f}\n")
    
    # Save final checkpoint
    checkpoint_path = os.path.join(save_dir, f"agent_{env_family}_{reward_type}.pt")
    agent.save(checkpoint_path)
    print(f"\nCheckpoint saved to {checkpoint_path}")
    
    return train_stats


def run_comparison(
    num_epochs: int = cfg.NUM_EPOCHS,
    env_families: list = ["standard", "heterogeneous_creators", "non_orthogonal_users"],
    output_dir: str = "./results",
):
    """
    Train RL agent and compare against baseline on multiple environment families.
    
    Args:
        num_epochs: Number of training epochs
        env_families: List of environment distributions to evaluate on
        output_dir: Directory to save results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize agent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create a dummy environment to get state/action dimensions
    dummy_env = CreatorOptimizationEnv()
    state_dim = dummy_env.state_dim
    action_dim = dummy_env.action_dim
    
    agent = PPOAgent(state_dim=state_dim, action_dim=action_dim, device=device)
    
    # Train on standard environment
    print("\n" + "="*60)
    print("TRAINING PHASE")
    print("="*60)
    
    train_stats = train_ppo_agent(
        agent,
        env_family="standard",
        reward_type="R1",
        num_epochs=num_epochs,
        save_dir=os.path.join(output_dir, "checkpoints"),
        eval_frequency=max(1, num_epochs // 5),
    )
    
    # Save training statistics
    with open(os.path.join(output_dir, "training_stats.json"), "w") as f:
        json.dump(train_stats, f, indent=2)
    
    # Evaluation on multiple environments and reward types
    print("\n" + "="*60)
    print("EVALUATION PHASE")
    print("="*60)
    
    comparison_results = {}
    
    for env_family in env_families:
        print(f"\nEvaluating on {env_family}...")
        
        # Baseline initialization
        baseline = AdaptiveYaoBaseline(num_groups=cfg.NUM_USER_GROUPS)
        
        # Compare agent vs baseline
        comparison = ComparisonEvaluator.compare_on_environment(
            agent,
            agent.select_action,
            baseline,
            env_family=env_family,
            num_steps=cfg.NUM_EPOCHS,
        )
        
        comparison_results[env_family] = comparison
    
    # Generate comparison report
    report = ComparisonEvaluator.comparison_report(comparison_results)
    print("\n" + report)
    
    with open(os.path.join(output_dir, "comparison_report.txt"), "w") as f:
        f.write(report)
    
    # Save comparison results
    with open(os.path.join(output_dir, "comparison_results.json"), "w") as f:
        json.dump(comparison_results, f, indent=2)
    
    # Fairness Pareto frontier
    print("\nComputing fairness Pareto frontier...")
    frontier = fairness_pareto_frontier(
        agent,
        agent.select_action,
        lambdas=np.linspace(0, 1, 11),
        env_family="standard",
        num_steps=50,
    )
    
    with open(os.path.join(output_dir, "pareto_frontier.json"), "w") as f:
        json.dump(frontier, f, indent=2)
    
    print(f"\nResults saved to {output_dir}")
    print(f"- Training stats: {os.path.join(output_dir, 'training_stats.json')}")
    print(f"- Comparison report: {os.path.join(output_dir, 'comparison_report.txt')}")
    print(f"- Pareto frontier: {os.path.join(output_dir, 'pareto_frontier.json')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agent for creator-user optimization")
    parser.add_argument("--num-epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--output-dir", type=str, default="./results", help="Output directory")
    parser.add_argument("--reward-type", type=str, default="R1", help="Reward formulation (R1/R2/R3/R4)")
    parser.add_argument("--env-family", type=str, default="standard", help="Environment family")
    
    args = parser.parse_args()
    
    # Quick training run
    print("\nRunning comprehensive comparison...")
    run_comparison(
        num_epochs=args.num_epochs,
        output_dir=args.output_dir,
    )
