# Getting Started

This directory contains a complete implementation of an RL-based system for optimizing creator-user interactions in recommendation platforms.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Tests & Verification
```bash
python quick_start.py
```

This will validate all installations and run basic tests of each component.

### 3. Try Examples
```bash
python examples.py
```

This demonstrates all features:
- Basic PPO training
- Reward formulation ablation
- Environment robustness testing
- Pareto frontier analysis
- Viability dynamics (stretch goal)

### 4. Train Complete Model
```bash
# Local CPU training
python train.py --num-epochs 100 --output-dir ./results

# GPU training via Modal (requires Modal account)
modal run modal_app.py --num-epochs 100
```

## Project Structure

### Core Files (alphabetical)

| File | Purpose | Lines |
|------|---------|-------|
| `config.py` | Configuration parameters | 80 |
| `simulator.py` | Creator-user dynamics simulator | 550+ |
| `rl_agent.py` | PPO Actor-Critic implementation | 400+ |
| `rewards.py` | Reward formulations (R1-R4) | 180 |
| `baseline.py` | Yao et al. closed-form baseline | 250 |
| `environment.py` | RL environment wrapper | 380 |
| `evaluation.py` | Metrics and comparison harness | 450+ |
| `train.py` | Local training script | 400+ |
| `modal_app.py` | GPU training via Modal | 400+ |
| `stretch_viability.py` | Provider viability stretch goal | 300+ |
| `examples.py` | Complete working examples | 400+ |
| `quick_start.py` | Installation & verification | 350+ |

### Documentation

| File | Content |
|------|---------|
| `README.md` | Comprehensive project documentation |
| `IMPLEMENTATION_SUMMARY.md` | Technical implementation details |
| `GETTING_STARTED.md` | This file |

## What's Implemented

✅ **Core Simulator**: Creator-user interaction dynamics with multiple behavior types
✅ **PPO Agent**: Actor-Critic reinforcement learning with GAE advantages
✅ **Multiple Rewards**: R1 (welfare), R2 (spread fairness), R3 (worst-case fairness), R4 (combined)
✅ **Baseline**: Yao et al. multiplicative weight update rule for comparison
✅ **Environments**: 4 different environment families for robustness testing
✅ **Evaluation**: Comprehensive metrics and comparison framework
✅ **GPU Training**: Modal serverless GPU support with automatic allocation
✅ **Stretch Goals**: Provider viability dynamics implementation

## Next Steps

### To understand the system:
1. Read [README.md](README.md) - Complete overview
2. Read [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) - Technical details
3. Run `python quick_start.py` - Verify setup
4. Run `python examples.py` - See it in action

### To run experiments:
1. **Local training**: `python train.py --num-epochs 50`
2. **Reward ablation**: Modify reward_type in train.py, re-train
3. **Different environments**: `python train.py --env-family heterogeneous_creators`
4. **GPU training**: `modal run modal_app.py --num-epochs 200`

### To modify the system:
1. **New reward function**: Add method to `RewardComputer` in rewards.py
2. **New creator behavior**: Add method to `Simulator` in simulator.py
3. **New environment**: Add case to `create_environment()` in simulator.py
4. **Different architecture**: Modify `ACTOR_HIDDEN_DIMS` in config.py

## File Descriptions

### Configuration (`config.py`)
Central place for all hyperparameters:
- Environment: 18 user groups, 50 creators, 16-dim embeddings
- Training: Learning rate 3e-4, PPO clip 0.2, batch size 64
- Rewards: Fairness lambda 0.1 (default)
- Network: 256-256 hidden layer dimensions

### Simulator (`simulator.py`)
Models strategic creator behavior:
- **CreatorState**: Position in embedding space, utility, behavior type
- **UserGroup**: Centroid location, population size
- **Simulator**: Manages creators reaching local Nash equilibrium
- **Creator Types**: Local-search (original), gradient-following, noisy
- **Environment Families**: Standard, heterogeneous, non-orthogonal, non-stationary

Key method: `step(new_weights)` executes one epoch
1. Updates platform weights
2. Runs creators to equilibrium  
3. Returns outcomes (utilities, positions, etc.)

### RL Agent (`rl_agent.py`)
Implements PPO with continuous action space:
- **Actor**: Maps state → (µ, σ) for Gaussian policy
- **Critic**: Maps state → value estimate
- **PPOAgent**: Manages training with:
  - GAE advantage computation
  - PPO clipped objective
  - Entropy regularization
  - Mini-batch gradient descent

Key method: `select_action(state, training)` for policy rollout
Key method: `update(states, actions, log_probs, advantages, returns)` for training

### Rewards (`rewards.py`)
Four reward formulations to test learning vs objectives:
- **R1**: Pure welfare (apples-to-apples baseline)
- **R2**: Welfare - λ·std(utilities) → spread fairness
- **R3**: Welfare - λ·MaxRegret → worst-case fairness
- **R4**: Welfare with both penalties → combined fairness

Test hypothesis: Does R2/R3 beat R1? Learning vs fairness tradeoff?

### Baseline (`baseline.py`)
Yao et al.'s hand-derived rule:
```
w_new = w_old ⊙ exp(learning_rate · gradient)
```
Where gradient ≈ (utility - mean_utility) / mean_utility

Two variants:
- **YaoBaseline**: Fixed learning rate (0.1) + clipping
- **AdaptiveYaoBaseline**: Decaying learning rate lr(t) = lr_0 / √(t+1)

Use to verify: Does RL outperform closed-form on same environments?

### Environment (`environment.py`)
Converts simulator to RL environment:
- **State**: [weights, utilities, populations, creator_histogram]
- **Action**: ∈ ℝ^G, mapped as w_new = w_old ⊙ exp(a)
- **Reward**: From RewardComputer (R1/R2/R3/R4)
- **Step**: Calls simulator.step(), returns (s', r, done, info)

### Evaluation (`evaluation.py`)
Comprehensive metrics and comparison:
- **EvaluationMetrics**: Tracks welfare, fairness gap, spread
- **ComparisonEvaluator**: Side-by-side RL vs baseline comparison
- **Pareto frontier**: Sweep λ to show welfare-fairness tradeoff
- **Reward ablation**: Test R1/R2/R3/R4 on same environment

### Training (`train.py`)
Main training loop:
1. Collect trajectory data (states, actions, rewards)
2. Compute advantages via GAE
3. Update actor and critic networks
4. Periodic evaluation on test environments
5. Save checkpoints and logs

Run with:
```bash
python train.py --num-epochs 100 --output-dir ./results
```

### Modal GPU (`modal_app.py`)
Serverless GPU training:
- `train_on_gpu()`: Same training loop, runs on Modal GPU
- `evaluate_on_gpu()`: Evaluation on GPU
- Automatic device detection and allocation
- No setup required (Modal handles infrastructure)

Run with:
```bash
modal run modal_app.py --num-epochs 100
```

### Examples (`examples.py`)
Six runnable examples:
1. **Basic training**: Quick PPO training loop
2. **Reward ablation**: Compare R1/R2/R3/R4
3. **Environment robustness**: Test on multiple families
4. **Pareto frontier**: Welfare vs fairness tradeoff
5. **Viability dynamics**: Stretch goal - creator survival
6. **State features**: Understanding state importance

Run all with:
```bash
python examples.py
```

### Quick Start (`quick_start.py`)
Installation verification and testing:
1. Check all dependencies installed
2. Test each module (simulator, agent, environment, etc.)
3. Run a complete 10-step training episode
4. Report results and next steps

Run with:
```bash
python quick_start.py
```

## Output & Results

When you run training, outputs are saved to `./results/`:

```
results/
├── checkpoints/
│   └── agent_standard_R1.pt          # Trained model weights
├── training_stats.json               # Episode rewards and metrics
├── comparison_report.txt              # Human-readable comparison vs baseline
├── comparison_results.json            # Structured comparison data
└── pareto_frontier.json               # Welfare-fairness tradeoff curve
```

Example report excerpt:
```
STANDARD
- avg_welfare: RL=250.4, Baseline=245.1, Δ=+5.3 (+2.2%)
- avg_fairness_gap: RL=1.2, Baseline=2.4, Δ=+1.2 (+50% improvement)
- avg_spread: RL=0.8, Baseline=1.5, Δ=+0.7 (+47% improvement)
```

## Common Tasks

### Run quick validation
```bash
python quick_start.py
```

### Train for 50 epochs locally
```bash
python train.py --num-epochs 50 --output-dir ./my_results
```

### Train with R2 reward (spread fairness)
Edit `train.py`, change `reward_type="R1"` to `reward_type="R2"`, run training

### Test on heterogeneous creators
Edit `train.py`, change `env_family="standard"` to `env_family="heterogeneous_creators"`

### Use GPU (Modal)
```bash
pip install modal
modal token new
modal run modal_app.py --num-epochs 100
```

### Run a single example
```python
from examples import example_3_environment_robustness
example_3_environment_robustness()
```

## Troubleshooting

### "ModuleNotFoundError" when running
```bash
pip install -r requirements.txt
```

### CUDA out of memory
Reduce batch size in config.py: `BATCH_SIZE = 32` → `BATCH_SIZE = 16`

### Slow training
Use GPU: `modal run modal_app.py` instead of local CPU

### Weights diverging
Reduce learning rate in config.py: `LEARNING_RATE = 3e-4` → `LEARNING_RATE = 1e-4`

## Key References

1. **Project Objective**: Yao et al. (KDD 2024) - Hand-derived weight-update rule
2. **RL Algorithm**: PPO from OpenAI (Schulman et al. 2017)
3. **Stretch Goal**: Mladenov et al. (ICML 2020) - Provider viability
4. **Framework**: PyTorch for neural networks, NumPy for numerics

## Architecture Diagram

```
                    ┌─────────────────┐
                    │  RL Agent (PPO) │
                    │  A(μ,σ) C(V)    │
                    └────────┬────────┘
                             │ a = action
                    ┌────────▼────────┐
                    │  RL Environment │
                    │  w_new=w⊙exp(a) │
                    └────────┬────────┘
                             │ w_new
                    ┌────────▼────────┐
                    │   Simulator     │
                    │  Equilibration  │
                    │  Outcome(u, s)  │
                    └────────┬────────┘
                             │ u_g
                    ┌────────▼────────┐
                    │   Reward Func   │
                    │   R1/R2/R3/R4   │
                    └────────┬────────┘
                             │ r
                    [Feed back to Agent]
```

## Support

For questions:
1. Check [README.md](README.md) for detailed docs
2. Review [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md) for architecture
3. Run `python quick_start.py` to test setup
4. Review code comments in core files

Happy experimenting!
