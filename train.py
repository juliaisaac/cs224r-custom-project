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
import wandb


def train_ppo_agent(
    agent: PPOAgent,
    env_family: str = "standard",
    reward_type: str = "R1",
    fairness_lambda: float = cfg.FAIRNESS_LAMBDA,
    num_epochs: int = cfg.NUM_EPOCHS,
    save_dir: str = "./checkpoints",
    eval_frequency: int = 10,
    skip_eval: bool = False,
    log_frequency: int | None = None,
    use_wandb: bool = True,
    wandb_project: str = "custom-project",
    wandb_run_name: str = "run1",
) -> dict:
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

    _wandb_run = wandb.init(
        project=wandb_project,
        name=wandb_run_name,
        config={
            "env_family": env_family,
            "reward_type": reward_type,
            "fairness_lambda": fairness_lambda,
            "num_epochs": num_epochs,
        },
    )
    print(f"WandB run initialized: project={wandb_project}, name={wandb_run_name}")
    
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

    # Per-step trackers for progress reporting
    per_step_rewards = []
    per_step_welfares = []
    per_step_fairness_gaps = []

    # Determine logging frequency (default: 20 logs across training)
    if log_frequency is None:
        log_frequency = max(1, num_epochs // 20)

    start_time = datetime.now()
    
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

        # Track per-step values for progress reporting
        per_step_rewards.append(reward)
        per_step_welfares.append(info["welfare"])
        per_step_fairness_gaps.append(info["fairness_gap"])
        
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

            # Log to wandb
            step = len(train_stats["episode_rewards"])
            wandb.log(
                {
                    "episode_reward": float(cumulative_reward),
                    "welfare": float(cumulative_welfare / num_epochs),
                    "fairness_gap": float(cumulative_fairness_gap / num_epochs),
                    "epoch": step,
                },
                step=step,
            )
            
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
        
        # Periodic evaluation (run every `eval_frequency` epochs regardless of episode termination)
        if (epoch + 1) % eval_frequency == 0:
            steps_so_far = epoch + 1
            print(f"\n[Eval at epoch {steps_so_far}]")
            metrics, _ = ComparisonEvaluator.evaluate_rl_agent(
                agent,
                agent.select_action,
                env_family=env_family,
                reward_type=reward_type,
                num_steps=50,
            )
            summary = metrics.get_summary()
            train_stats["eval_results"][steps_so_far] = summary

            # Compute return statistics from recorded welfare per eval step
            welfare_vals = np.array(metrics.metrics["welfare"]) if hasattr(metrics, "metrics") else np.array([])
            if welfare_vals.size > 0:
                eval_avg = float(np.mean(welfare_vals))
                eval_std = float(np.std(welfare_vals))
                eval_min = float(np.min(welfare_vals))
                eval_max = float(np.max(welfare_vals))
            else:
                eval_avg = eval_std = eval_min = eval_max = 0.0

            print(f"Eval Welfare: {summary['avg_welfare']:.4f}\n")

            # Log detailed eval stats to Weights & Biases
            if use_wandb:
                wandb.log(
                    {
                        "eval/steps": steps_so_far,
                        "eval/avg_return": eval_avg,
                        "eval/std_return": eval_std,
                        "eval/min_return": eval_min,
                        "eval/max_return": eval_max,
                    },
                    step=steps_so_far,
                )

                # Optionally run full baseline comparisons; guarded by `skip_eval`
                if not skip_eval:
                    env_families_to_compare = [
                        "standard",
                        "heterogeneous_creators",
                        "non_orthogonal_users",
                    ]

                    comparison_results = {}
                    print("\n" + "=" * 60)
                    print("EVALUATION PHASE")
                    print("=" * 60 + "\n")

                    for ef in env_families_to_compare:
                        print(f"Evaluating on {ef}...\n")
                        baseline = AdaptiveYaoBaseline(num_groups=cfg.NUM_USER_GROUPS)
                        comp = ComparisonEvaluator.compare_on_environment(
                            agent, agent.select_action, baseline, env_family=ef, num_steps=50
                        )
                        comparison_results[ef] = comp

                    # Pretty-print comparison report
                    print("\n" + "=" * 60)
                    print("RL Agent vs Baseline Comparison Report")
                    print("=" * 60 + "\n\n")

                    for ef in env_families_to_compare:
                        rl_summary = comparison_results[ef]["rl"]
                        baseline_summary = comparison_results[ef]["baseline"]
                        print(ef.upper())
                        print("-" * 40)

                        # avg_welfare
                        rl_w = float(rl_summary.get("avg_welfare", 0.0))
                        bl_w = float(baseline_summary.get("avg_welfare", 0.0))
                        delta_w = rl_w - bl_w
                        pct_w = (delta_w / (abs(bl_w) + 1e-8)) * 100.0
                        print(f"avg_welfare         : RL={rl_w:8.4f}, Baseline={bl_w:8.4f}, Δ={delta_w:+7.4f} ({pct_w:+.1f}%)")

                        # avg_fairness_gap
                        rl_fg = float(rl_summary.get("avg_fairness_gap", 0.0))
                        bl_fg = float(baseline_summary.get("avg_fairness_gap", 0.0))
                        delta_fg = bl_fg - rl_fg
                        pct_fg = (delta_fg / (abs(bl_fg) + 1e-8)) * 100.0
                        print(f"avg_fairness_gap    : RL={rl_fg:7.4f}, Baseline={bl_fg:7.4f}, Δ={delta_fg:+7.4f} ({pct_fg:+.1f}%)")

                        # avg_spread
                        rl_sp = float(rl_summary.get("avg_spread", 0.0))
                        bl_sp = float(baseline_summary.get("avg_spread", 0.0))
                        delta_sp = bl_sp - rl_sp
                        pct_sp = (delta_sp / (abs(bl_sp) + 1e-8)) * 100.0
                        print(f"avg_spread          : RL={rl_sp:7.4f}, Baseline={bl_sp:7.4f}, Δ={delta_sp:+7.4f} ({pct_sp:+.1f}%)\n")

                        # Log per-env summaries to W&B
                        if use_wandb:
                            wandb.log(
                                {
                                    f"report/{ef}/rl_avg_welfare": rl_w,
                                    f"report/{ef}/baseline_avg_welfare": bl_w,
                                    f"report/{ef}/rl_avg_fairness_gap": rl_fg,
                                    f"report/{ef}/baseline_avg_fairness_gap": bl_fg,
                                    f"report/{ef}/rl_avg_spread": rl_sp,
                                    f"report/{ef}/baseline_avg_spread": bl_sp,
                                    f"report/{ef}/delta_welfare": delta_w,
                                },
                                step=steps_so_far,
                            )

                    print("\n" + "=" * 60 + f" after every {eval_frequency} steps\n")

        # Periodic progress reporting (console + wandb)
        if (epoch + 1) % log_frequency == 0 or (epoch + 1) == num_epochs:
            now = datetime.now()
            elapsed = (now - start_time).total_seconds()
            steps_done = epoch + 1
            frac = steps_done / max(1, num_epochs)
            eta_seconds = elapsed * (1.0 / max(1e-6, frac) - 1.0)
            eta_minutes = eta_seconds / 60.0

            # Compute averages over all steps so far
            if len(per_step_rewards) > 0:
                avg_reward = float(np.mean(per_step_rewards))
                avg_welfare = float(np.mean(per_step_welfares))
                avg_fairness = float(np.mean(per_step_fairness_gaps))
            else:
                avg_reward = avg_welfare = avg_fairness = 0.0

            print(
                f"[Progress] Epoch {steps_done}/{num_epochs} — avg_reward={avg_reward:.4f}, "
                f"avg_welfare={avg_welfare:.4f}, avg_fairness={avg_fairness:.4f}, ETA={eta_minutes:.1f}m"
            )

            if use_wandb:
                wandb.log(
                    {
                        "progress/epoch": steps_done,
                        "progress/avg_reward": avg_reward,
                        "progress/avg_welfare": avg_welfare,
                        "progress/avg_fairness": avg_fairness,
                        "progress/eta_minutes": eta_minutes,
                    },
                    step=steps_done,
                )
    
    # Save final checkpoint
    checkpoint_path = os.path.join(save_dir, f"agent_{env_family}_{reward_type}.pt")
    agent.save(checkpoint_path)
    print(f"\nCheckpoint saved to {checkpoint_path}")

    wandb.save(checkpoint_path)
    wandb.finish()
    
    return train_stats


def run_comparison(
    num_epochs: int = cfg.NUM_EPOCHS,
    env_families: list = ["standard", "heterogeneous_creators", "non_orthogonal_users"],
    output_dir: str = "./results",
    use_wandb: bool = True,
    wandb_project: str = "custom-project",
    wandb_run_name: str = "run1",
    eval_frequency: int = None,
    log_frequency: int = None,
    skip_eval: bool = False,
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
    
    # Determine evaluation frequency (default: 5 checkpoints across training)
    if eval_frequency is None:
        eval_frequency = max(1, num_epochs // 5)

    train_stats = train_ppo_agent(
        agent,
        env_family="standard",
        reward_type="R1",
        num_epochs=num_epochs,
        save_dir=os.path.join(output_dir, "checkpoints"),
        eval_frequency=eval_frequency,
        log_frequency=log_frequency,
        skip_eval=skip_eval,
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
    )
    
    # Save training statistics
    with open(os.path.join(output_dir, "training_stats.json"), "w") as f:
        json.dump(train_stats, f, indent=2)
    
    if not skip_eval:
        # Evaluation on multiple environments and reward types
        print("\n" + "=" * 60)
        print("EVALUATION PHASE")
        print("=" * 60)
        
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
    else:
        print(f"\nSkipping final evaluation as requested. Training stats saved to {os.path.join(output_dir, 'training_stats.json')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agent for creator-user optimization")
    parser.add_argument("--num-epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--output-dir", type=str, default="./results", help="Output directory")
    parser.add_argument("--reward-type", type=str, default="R1", help="Reward formulation (R1/R2/R3/R4)")
    parser.add_argument("--env-family", type=str, default="standard", help="Environment family")
    parser.add_argument("--use-wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default="custom-project", help="WandB project name")
    parser.add_argument("--wandb-run-name", type=str, default="run1", help="WandB run name")
    parser.add_argument("--eval-frequency", type=int, default=1000, help="Evaluate every N epochs (default: num_epochs//5)")
    parser.add_argument("--log-frequency", type=int, default=None, help="Log progress every N epochs (default: num_epochs//20)")
    parser.add_argument("--skip-eval", action="store_true", help="Skip final baseline evaluation and comparisons")
    
    args = parser.parse_args()
    
    # Quick training run
    print("\nRunning comprehensive comparison...")
    run_comparison(
        num_epochs=args.num_epochs,
        output_dir=args.output_dir,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        eval_frequency=args.eval_frequency,
        log_frequency=args.log_frequency,
        skip_eval=args.skip_eval,
    )
