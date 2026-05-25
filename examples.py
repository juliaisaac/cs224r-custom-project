"""
Example script demonstrating complete workflow:
1. Train RL agent
2. Compare against baseline
3. Evaluate on multiple environment families
4. Generate Pareto frontier
5. Test stretch extension (viability)
"""

import numpy as np
import torch
import json
from pathlib import Path
import config as cfg
from environment import CreatorOptimizationEnv
from rl_agent import PPOAgent
from baseline import YaoBaseline, AdaptiveYaoBaseline
from evaluation import ComparisonEvaluator, EvaluationMetrics, fairness_pareto_frontier
from stretch_viability import ViabilityEnvironment, ViabilityRewardComputer


def example_1_basic_training():
    """Example 1: Basic PPO training on standard environment."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic PPO Training")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Create environment
    env = CreatorOptimizationEnv(
        env_family="standard",
        reward_type="R1",
        max_steps=30,
    )
    
    print(f"Environment: standard")
    print(f"State Dim: {env.state_dim}, Action Dim: {env.action_dim}")
    print(f"Device: {device}\n")
    
    # Initialize agent
    agent = PPOAgent(state_dim=env.state_dim, action_dim=env.action_dim, device=device)
    
    # Quick training loop (30 steps = 1 episode)
    state = env.reset()
    episode_states = []
    episode_actions = []
    episode_rewards = []
    episode_values = []
    episode_log_probs = []
    
    cumulative_reward = 0.0
    
    for step in range(30):
        action = agent.select_action(state, training=True)
        
        # Get value and log_prob
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            value = agent.critic(state_tensor).item()
            action_tensor = torch.FloatTensor(action).unsqueeze(0).to(device)
            log_prob, _ = agent.actor.evaluate(state_tensor, action_tensor)
            log_prob = log_prob.item()
        
        state, reward, done, info = env.step(action)
        
        episode_states.append(state)
        episode_actions.append(action)
        episode_rewards.append(reward)
        episode_values.append(value)
        episode_log_probs.append(log_prob)
        cumulative_reward += reward
        
        if done:
            break
    
    # Update agent
    states = np.array(episode_states)
    actions = np.array(episode_actions)
    rewards = np.array(episode_rewards)
    values = np.array(episode_values)
    old_log_probs = np.array(episode_log_probs)
    dones = np.zeros_like(rewards)
    dones[-1] = 1.0
    
    advantages, returns = agent.compute_advantages(rewards, values, dones)
    agent.update(states, actions, old_log_probs, advantages, returns)
    
    print(f"Episode Reward: {cumulative_reward:.4f}")
    print(f"Average Welfare: {info['welfare']:.4f}")
    print(f"Training complete!")


def example_2_reward_ablation():
    """Example 2: Compare different reward formulations."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Reward Formulation Ablation")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Initialize agent
    env = CreatorOptimizationEnv()
    agent = PPOAgent(state_dim=env.state_dim, action_dim=env.action_dim, device=device)
    
    reward_types = ["R1", "R2", "R3", "R4"]
    results = {}
    
    for reward_type in reward_types:
        print(f"\nEvaluating with reward type: {reward_type}")
        
        env = CreatorOptimizationEnv(
            env_family="standard",
            reward_type=reward_type,
            fairness_lambda=0.5,
            max_steps=20,
        )
        
        metrics = EvaluationMetrics()
        state = env.reset()
        
        for step in range(20):
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            metrics.record(info["group_utilities"])
            
            if done:
                break
        
        summary = metrics.get_summary()
        results[reward_type] = summary
        print(f"  Welfare: {summary['avg_welfare']:.4f}")
        print(f"  Fairness Gap: {summary['avg_fairness_gap']:.4f}")
    
    print("\nReward Ablation Results:")
    print(json.dumps(results, indent=2))


def example_3_environment_robustness():
    """Example 3: Test robustness across environment families."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Robustness Across Environment Families")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Initialize agent once
    env = CreatorOptimizationEnv()
    agent = PPOAgent(state_dim=env.state_dim, action_dim=env.action_dim, device=device)
    
    env_families = ["standard", "heterogeneous_creators", "non_orthogonal_users"]
    
    for env_family in env_families:
        print(f"\nEvaluating on environment: {env_family}")
        
        # Test RL agent
        metrics_rl, _ = ComparisonEvaluator.evaluate_rl_agent(
            agent,
            agent.select_action,
            env_family=env_family,
            num_steps=20,
        )
        
        # Test baseline
        baseline = AdaptiveYaoBaseline()
        metrics_baseline = ComparisonEvaluator.evaluate_baseline(
            baseline,
            env_family=env_family,
            num_steps=20,
        )
        
        rl_summary = metrics_rl.get_summary()
        baseline_summary = metrics_baseline.get_summary()
        
        print(f"  RL Welfare: {rl_summary['avg_welfare']:.4f}")
        print(f"  Baseline Welfare: {baseline_summary['avg_welfare']:.4f}")
        print(f"  RL Fairness Gap: {rl_summary['avg_fairness_gap']:.4f}")
        print(f"  Baseline Fairness Gap: {baseline_summary['avg_fairness_gap']:.4f}")


def example_4_pareto_frontier():
    """Example 4: Generate Pareto frontier of welfare vs fairness."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Welfare-Fairness Pareto Frontier")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    env = CreatorOptimizationEnv()
    agent = PPOAgent(state_dim=env.state_dim, action_dim=env.action_dim, device=device)
    
    print("\nComputing Pareto frontier...")
    frontier = fairness_pareto_frontier(
        agent,
        agent.select_action,
        lambdas=np.linspace(0, 1, 6),
        env_family="standard",
        num_steps=20,
    )
    
    print("\nLambda | Avg Welfare | Avg Fairness Gap | Spread")
    print("-" * 50)
    for i, lam in enumerate(frontier["lambdas"]):
        print(
            f"{lam:6.1f} | {frontier['welfares'][i]:11.4f} | "
            f"{frontier['fairness_gaps'][i]:16.4f} | {frontier['spreads'][i]:6.4f}"
        )


def example_5_viability_dynamics():
    """Example 5: Stretch extension - Creator viability dynamics."""
    print("\n" + "="*60)
    print("EXAMPLE 5: Stretch - Creator Viability Dynamics")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("\nComparing policies WITH and WITHOUT survival bonus...")
    
    # Environment without viability bonus
    env_no_bonus = ViabilityEnvironment(reward_type="R1", survival_bonus=0.0, max_steps=20)
    
    # Environment with viability bonus
    env_with_bonus = ViabilityEnvironment(reward_type="R1", survival_bonus=5.0, max_steps=20)
    
    agent_no_bonus = PPOAgent(state_dim=env_no_bonus.state_dim, action_dim=env_no_bonus.action_dim, device=device)
    agent_with_bonus = PPOAgent(state_dim=env_with_bonus.state_dim, action_dim=env_with_bonus.action_dim, device=device)
    
    results = {}
    
    for label, agent, env in [
        ("Without Survival Bonus", agent_no_bonus, env_no_bonus),
        ("With Survival Bonus (5x)", agent_with_bonus, env_with_bonus),
    ]:
        print(f"\n{label}:")
        state = env.reset()
        creators_alive_history = []
        welfare_history = []
        
        for step in range(20):
            action = agent.select_action(state, training=False)
            state, reward, done, info = env.step(action)
            
            creators_alive_history.append(info["creators_alive"])
            welfare_history.append(info["welfare"])
            
            if step % 5 == 0:
                print(f"  Step {step:2d}: Creators Alive={info['creators_alive']:2d}, Welfare={info['welfare']:7.2f}")
            
            if done:
                break
        
        results[label] = {
            "avg_creators_alive": float(np.mean(creators_alive_history)),
            "avg_welfare": float(np.mean(welfare_history)),
            "creators_exited": cfg.NUM_CREATORS - int(np.mean(creators_alive_history)),
        }
    
    print("\nViability Dynamics Results:")
    print(json.dumps(results, indent=2))


def example_6_state_feature_ablation():
    """Example 6: Ablate state features to understand importance."""
    print("\n" + "="*60)
    print("EXAMPLE 6: State Feature Importance")
    print("="*60)
    
    # Show current state configuration
    print("\nCurrent state features enabled:")
    for feature, enabled in cfg.STATE_FEATURES.items():
        print(f"  {feature}: {enabled}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # This would require creating variants with different features
    # For now, just show the configuration
    
    print("\nState dimension: ", end="")
    env = CreatorOptimizationEnv()
    print(f"{env.state_dim}")
    
    print("\nBreakdown of state features:")
    print(f"  Weight vector: {cfg.NUM_USER_GROUPS} dims")
    print(f"  Group utilities: {cfg.NUM_USER_GROUPS} dims")
    print(f"  Group sizes: {cfg.NUM_USER_GROUPS} dims")
    print(f"  Creator histogram: {cfg.STATE_FEATURES['histogram_bins']} dims")
    print(f"  Total: {cfg.NUM_USER_GROUPS * 3 + cfg.STATE_FEATURES['histogram_bins']} dims")
    
    print("\nTo ablate features, modify cfg.STATE_FEATURES and retrain.")


def main():
    """Run all examples."""
    examples = {
        "1": ("Basic Training", example_1_basic_training),
        "2": ("Reward Ablation", example_2_reward_ablation),
        "3": ("Environment Robustness", example_3_environment_robustness),
        "4": ("Pareto Frontier", example_4_pareto_frontier),
        "5": ("Viability Dynamics", example_5_viability_dynamics),
        "6": ("State Feature Ablation", example_6_state_feature_ablation),
    }
    
    print("\n" + "="*60)
    print("Creator-User Optimization RL - Examples")
    print("="*60)
    print("\nAvailable examples:")
    for key, (name, _) in examples.items():
        print(f"  {key}: {name}")
    
    print("\nRunning all examples...\n")
    
    for key in sorted(examples.keys()):
        name, func = examples[key]
        try:
            func()
        except Exception as e:
            print(f"\nError in {name}: {e}")
    
    print("\n" + "="*60)
    print("All examples complete!")
    print("="*60)


if __name__ == "__main__":
    main()
