import argparse
import os
import sys
import modal

# Path to project root
repo_root = os.path.abspath(os.path.dirname(__file__))

stub = modal.App("cs224r-train")

# Use a CUDA-enabled PyTorch image so GPU is available on the worker.
IMAGE = modal.Image.debian_slim(python_version="3.10").pip_install(
    "numpy>=1.21.0",
    "matplotlib>=3.5.0",
    "scikit-learn>=1.0.0",
    "wandb>=0.13.0",
)


@stub.function(image=IMAGE, gpu="A100", timeout=3600 * 8)
def modal_train(
    num_epochs: int = 100000,
    output_dir: str = "./results",
    use_wandb: bool = True,
    wandb_project: str = "custom-project",
    wandb_run_name: str = "run1",
):
    """Run the project's training remotely on a GPU-enabled Modal worker."""
    # Add mounted project path to sys.path and import the training entrypoint
    project_path = "/root/project"
    if project_path not in sys.path:
        sys.path.insert(0, project_path)

    from train import run_comparison

    run_comparison(
        num_epochs=num_epochs,
        output_dir=output_dir,
        use_wandb=use_wandb,
        wandb_project=wandb_project,
        wandb_run_name=wandb_run_name,
    )


def _cli():
    parser = argparse.ArgumentParser(description="Run training via Modal (GPU)")
    parser.add_argument("--num-epochs", type=int, default=100000)
    parser.add_argument("--output-dir", type=str, default="./results")
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="custom-project")
    parser.add_argument("--wandb-run-name", type=str, default="run1")

    args = parser.parse_args()

    # Schedule the remote run
    with stub.run():
        modal_train.call(
            num_epochs=args.num_epochs,
            output_dir=args.output_dir,
            use_wandb=args.use_wandb,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
        )


if __name__ == "__main__":
    _cli()
