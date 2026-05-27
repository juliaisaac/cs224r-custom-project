"""Run Yao-style baseline evaluations separately from training.

Usage:
    python run_yao.py --env-families standard heterogeneous_creators --num-steps 100 --output results/yao
"""
import argparse
import os
import json
import time
from datetime import datetime
import wandb
from baseline import YaoBaseline
from environment import CreatorOptimizationEnv
from evaluation import EvaluationMetrics
import config as cfg


def run_yao(
    env_families,
    num_steps,
    output_dir,
    use_wandb: bool = False,
    wandb_project: str = "custom-project",
    wandb_run_name: str = "yao-run",
    log_frequency: int | None = None,
):
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    # Determine logging cadence
    if log_frequency is None:
        log_frequency = max(1, num_steps // 20)

    # Initialize wandb if requested
    if use_wandb:
        try:
            wandb.init(project=wandb_project, name=wandb_run_name, config={"num_steps": num_steps})
            print(f"W&B initialized: project={wandb_project}, name={wandb_run_name}")
        except Exception as e:
            print(f"Warning: wandb init failed: {e}")
            use_wandb = False

    for ef in env_families:
        print(f"Running YaoBaseline on {ef} for {num_steps} steps...")
        baseline = YaoBaseline(num_groups=cfg.NUM_USER_GROUPS)

        env = CreatorOptimizationEnv(env_family=ef, reward_type="R1", max_steps=num_steps)
        metrics = EvaluationMetrics()

        state = env.reset()

        per_step_rewards = []
        per_step_welfares = []
        per_step_fairness = []

        start_time = time.time()

        for step in range(num_steps):
            # Baseline takes minimal action (preserve weights) — action is zeroed
            action = [0.0] * env.action_dim
            state, reward, done, info = env.step(action)

            # Baseline observes group utilities and updates weights
            group_utils = info["group_utilities"]
            baseline.update(group_utils)

            # Record metrics
            metrics.record(group_utils)
            per_step_rewards.append(reward)
            per_step_welfares.append(info.get("welfare", float(sum(group_utils))))
            per_step_fairness.append(info.get("fairness_gap", float(max(group_utils) - min(group_utils))))

            # Periodic progress reporting
            if (step + 1) % log_frequency == 0 or (step + 1) == num_steps:
                now = time.time()
                elapsed = now - start_time
                steps_done = step + 1
                frac = steps_done / max(1, num_steps)
                eta_seconds = elapsed * (1.0 / max(1e-6, frac) - 1.0)
                eta_minutes = eta_seconds / 60.0

                avg_reward = float(sum(per_step_rewards) / len(per_step_rewards)) if per_step_rewards else 0.0
                avg_welfare = float(sum(per_step_welfares) / len(per_step_welfares)) if per_step_welfares else 0.0
                avg_fairness = float(sum(per_step_fairness) / len(per_step_fairness)) if per_step_fairness else 0.0

                print(
                    f"[Progress] Epoch {steps_done}/{num_steps} — avg_reward={avg_reward:.4f}, "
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

            if done:
                break

        summary = metrics.get_summary()
        results[ef] = summary
        print(f"Summary for {ef}: {summary}\n")

    out_path = os.path.join(output_dir, "yao_baseline_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results written to {out_path}")

    if use_wandb:
        wandb.save(out_path)
        wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Yao baseline evaluations")
    parser.add_argument("--env-families", nargs="+", default=["standard"], help="List of environment families to run")
    parser.add_argument("--num-steps", type=int, default=cfg.NUM_EPOCHS, help="Number of steps per env")
    parser.add_argument("--output-dir", type=str, default="./results/yao", help="Where to save results")
    parser.add_argument("--use-wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb-project", type=str, default="custom-project", help="WandB project name")
    parser.add_argument("--wandb-run-name", type=str, default="yao-run", help="WandB run name")
    parser.add_argument("--log-frequency", type=int, default=None, help="Progress print/log every N steps")

    args = parser.parse_args()
    run_yao(
        args.env_families,
        args.num_steps,
        args.output_dir,
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        log_frequency=args.log_frequency,
    )
