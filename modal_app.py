"""Modal app for GPU-accelerated training of the RL agent."""

import modal
import numpy as np
import torch
import json
from pathlib import Path
import config as cfg
from environment import CreatorOptimizationEnv
from rl_agent import PPOAgent
from baseline import AdaptiveYaoBaseline
from evaluation import ComparisonEvaluator
import argparse


# Define the Modal app
app = modal.App(name="creator-optimization-rl")

# Create a custom image with required dependencies
image = (
    modal.Image.debian_slim()
    .pip_install(
        "numpy",
        "torch",
        "matplotlib",
        "scikit-learn",
    )
)


@app.function(
    image=image,
    gpu="any",  # Request any available GPU
    timeout=3600 * 2,  # 2 hour timeout
)
def train_on_gpu(
    num_epochs: int = 100,
    reward_type: str = "R1",
    env_family: str = "standard",
    fairness_lambda: float = 0.1,
) -> dict:
    """
    Train PPO agent on GPU.
    
    Args:
        num_epochs: Number of training epochs
        reward_type: Reward formulation (R1, R2, R3, R4)
        env_family: Environment distribution variant
        fairness_lambda: Fairness penalty weight
        
    Returns:
        Dictionary with training results and metrics
    """
    print(f"Starting GPU training on {torch.cuda.get_device_name(0)}")
    print(f"Available CUDA devices: {torch.cuda.device_count()}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Initialize environment
    env = CreatorOptimizationEnv(
        env_family=env_family,
        reward_type=reward_type,
        fairness_lambda=fairness_lambda,
        max_steps=num_epochs,
    )
    
    state_dim = env.state_dim
    action_dim = env.action_dim
    
    print(f"Environment: {env_family}")
    print(f"Reward Type: {reward_type}")
    print(f"State Dim: {state_dim}, Action Dim: {action_dim}")
    print(f"Training for {num_epochs} epochs on device: {device}\n")
    
    # Initialize agent
    agent = PPOAgent(state_dim=state_dim, action_dim=action_dim, device=device)
    
    train_stats = {
        "episode_rewards": [],
        "episode_welfares": [],
        "episode_fairness_gaps": [],
        "config": {
            "num_epochs": num_epochs,
            "reward_type": reward_type,
            "env_family": env_family,
            "fairness_lambda": fairness_lambda,
            "device": device,
        }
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
    episode_count = 0
    
    for epoch in range(num_epochs):
        # Agent selects action
        action = agent.select_action(state, training=True)
        
        # Step environment
        next_state, reward, done, info = env.step(action)
        
        # Compute value estimate
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            value = agent.critic(state_tensor).item()
        
        # Compute log probability of action
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            action_tensor = torch.FloatTensor(action).unsqueeze(0).to(device)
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
        
        # Episode complete
        if done:
            # Prepare batch for update
            states = np.array(episode_states)
            actions = np.array(episode_actions)
            rewards = np.array(episode_rewards)
            old_log_probs = np.array(episode_log_probs)
            values = np.array(episode_values)
            dones = np.zeros_like(rewards)
            dones[-1] = 1.0
            
            # Compute advantages and update
            advantages, returns = agent.compute_advantages(rewards, values, dones)
            agent.update(states, actions, old_log_probs, advantages, returns)
            
            # Record statistics
            episode_count += 1
            train_stats["episode_rewards"].append(float(cumulative_reward))
            train_stats["episode_welfares"].append(float(cumulative_welfare / num_epochs))
            train_stats["episode_fairness_gaps"].append(float(cumulative_fairness_gap / num_epochs))
            
            if episode_count % 5 == 0:
                print(
                    f"Episode {episode_count}: "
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
    
    print(f"\nTraining complete. Final episode stats:")
    print(f"  Average Reward: {np.mean(train_stats['episode_rewards']):.4f}")
    print(f"  Average Welfare: {np.mean(train_stats['episode_welfares']):.4f}")
    print(f"  Average Fairness Gap: {np.mean(train_stats['episode_fairness_gaps']):.4f}")
    
    return train_stats


@app.function(
    image=image,
    gpu="any",
    timeout=3600,
)
def evaluate_on_gpu(
    num_steps: int = 50,
    env_families: list = ["standard", "heterogeneous_creators", "non_orthogonal_users"],
) -> dict:
    """
    Evaluate trained agent on multiple environment families using GPU.
    
    Args:
        num_steps: Number of evaluation steps per environment
        env_families: List of environment variants to evaluate
        
    Returns:
        Evaluation results dictionary
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running evaluation on {device}")
    
    # Create dummy environment to get dimensions
    env = CreatorOptimizationEnv()
    state_dim = env.state_dim
    action_dim = env.action_dim
    
    # Initialize agent (would normally load from checkpoint)
    agent = PPOAgent(state_dim=state_dim, action_dim=action_dim, device=device)
    
    eval_results = {}
    
    for env_family in env_families:
        print(f"\nEvaluating on {env_family}...")
        
        baseline = AdaptiveYaoBaseline(num_groups=cfg.NUM_USER_GROUPS)
        
        comparison = ComparisonEvaluator.compare_on_environment(
            agent,
            agent.select_action,
            baseline,
            env_family=env_family,
            num_steps=num_steps,
        )
        
        eval_results[env_family] = comparison
        print(f"Results for {env_family}:")
        print(f"  RL Welfare: {comparison['rl']['avg_welfare']:.4f}")
        print(f"  Baseline Welfare: {comparison['baseline']['avg_welfare']:.4f}")
    
    return eval_results


@app.local_entrypoint()
def main():
    """Local entry point for running training and evaluation on Modal."""
    parser = argparse.ArgumentParser(description="Modal GPU training for creator-optimization RL")
    parser.add_argument("--num-epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--reward-type", type=str, default="R1", help="Reward formulation")
    parser.add_argument("--env-family", type=str, default="standard", help="Environment family")
    parser.add_argument("--fairness-lambda", type=float, default=0.1, help="Fairness weight")
    parser.add_argument("--eval-only", action="store_true", help="Skip training, evaluate only")
    parser.add_argument("--output-dir", type=str, default="./modal_results", help="Output dir")
    
    args = parser.parse_args()
    
    print(f"Launching Modal GPU job...")
    print(f"Config: epochs={args.num_epochs}, reward={args.reward_type}, env={args.env_family}\n")
    
    # Run training on GPU
    if not args.eval_only:
        print("Running TRAINING phase on GPU...")
        train_results = train_on_gpu.remote(
            num_epochs=args.num_epochs,
            reward_type=args.reward_type,
            env_family=args.env_family,
            fairness_lambda=args.fairness_lambda,
        )
        
        print("\nTraining Results:")
        print(json.dumps(train_results, indent=2))
        
        # Save to local file
        Path(args.output_dir).mkdir(exist_ok=True)
        with open(f"{args.output_dir}/training_results.json", "w") as f:
            json.dump(train_results, f, indent=2)
        print(f"\nResults saved to {args.output_dir}/training_results.json")
    
    # Run evaluation on GPU
    print("\n" + "="*60)
    print("Running EVALUATION phase on GPU...")
    eval_results = evaluate_on_gpu.remote(
        num_steps=50,
        env_families=["standard", "heterogeneous_creators", "non_orthogonal_users"],
    )
    
    print("\nEvaluation Results:")
    print(json.dumps(eval_results, indent=2))
    
    Path(args.output_dir).mkdir(exist_ok=True)
    with open(f"{args.output_dir}/evaluation_results.json", "w") as f:
        json.dump(eval_results, f, indent=2)
    print(f"\nResults saved to {args.output_dir}/evaluation_results.json")
    
    print("\n" + "="*60)
    print("Modal job complete!")


if __name__ == "__main__":
    main()
