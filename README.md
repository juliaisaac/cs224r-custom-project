# RL-Based Recommendation Platform Optimization

This project implements a reinforcement learning approach to discover intervention policies for recommendation platforms, addressing the work of [Yao et al. (KDD 2024)](https://arxiv.org/abs/2404.03409).

## Overview

Recommendation platforms face the challenge of suboptimal equilibria when using myopic, viewer-centric matching. Creators may converge to content strategies that ignore minority user groups, reducing global welfare and fairness.

**Our Approach:** Instead of hand-deriving weight-update rules under restrictive assumptions, we train a PPO-based agent end-to-end to learn an intervention policy that:

1. **Maximizes aggregate welfare** - Total utility across all users
2. **Improves fairness** - Through spread and worst-case penalties  
3. **Generalizes robustly** - Across diverse creator behaviors and user distributions
4. **Removes model assumptions** - Works without orthogonal user basis or infinitely many creators

## Project Structure

```
├── config.py              # Configuration parameters
├── simulator.py           # Creator-user dynamics simulator
├── rl_agent.py            # PPO Actor-Critic networks
├── rewards.py             # Reward formulations (R1, R2, R3, R4)
├── baseline.py            # Yao et al. closed-form baseline
├── environment.py         # RL environment wrapper
├── evaluation.py          # Comparison & metrics evaluation
├── train.py               # Local training script
├── modal_app.py           # GPU training via Modal
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## Key Components

### 1. Simulator (`simulator.py`)

Models strategic creator-user interactions:

- **State Space**: G ≈ 15-20 user groups, N creators in d=16 dimensional embedding space
- **Dynamics**: Creators use local-search (sample perturbation, accept if utility improves)
- **Relevance**: Negative squared Euclidean distance σ_i,g = -||s_i - x_g||²
- **Matching**: Softmax over relevance scores P_i,g = exp(σ_i,g) / Σ_j exp(σ_j,g)
- **Utility**: u_i = Σ_g w_g · σ_i,g · P_i,g under platform weights w

**Creator Types**:
- Local-search: Original behavior from Yao et al.
- Gradient-following: Estimate gradient via finite differences
- Noisy: Weak optimization with high acceptance threshold

**Environment Families**:
1. **Standard**: Orthogonal users, homogeneous creators, stationary preferences
2. **Heterogeneous Creators**: Mixed behavior types (60% local-search, 25% gradient, 15% noisy)
3. **Non-Orthogonal Users**: Overlapping user clusters (violates derivation assumptions)
4. **Non-Stationary**: User preferences shift over time

### 2. Reward Formulations (`rewards.py`)

**R1 - Welfare Only** (apples-to-apples baseline):
```
R = Σ_g ū_g
```

**R2 - Welfare with Spread Penalty**:
```
R = Σ_g ū_g - λ · std(ū_1, ..., ū_G)
```
Penalizes inequality across groups.

**R3 - Welfare with Worst-Case Penalty**:
```
R = Σ_g ū_g - λ · MaxRegret
```
Where MaxRegret = max_utility - min_utility

**R4 - Combined Fairness** (both spread and worst-case):
```
R = Σ_g ū_g - λ₁ · std(ū) - λ₂ · MaxRegret
```

### 3. RL Agent (`rl_agent.py`)

**Actor-Critic Architecture**:

- **Actor**: Maps state → policy over weight adjustments
  - Output: mean and std for Gaussian policy
  - Action space: a ∈ ℝ^G, mapped to weights via w_new = w_old ⊙ exp(a)
  
- **Critic**: Estimates state value for advantage computation

**Training Algorithm**: Proximal Policy Optimization (PPO)
- Clipped objective: min(ratio · advantage, clip(ratio) · advantage)
- Entropy regularization for exploration
- Generalized Advantage Estimation (GAE) for advantage computation

### 4. State Space

Concatenation of:
1. Current weight vector w
2. Recent group-wise average utilities ū_g
3. Group population sizes n_g
4. Creator position histogram (summary of ecosystem state)

### 5. Baseline Comparison (`baseline.py`)

**Yao et al. Multiplicative Update Rule**:
```
w_g^new = w_g^old · exp(learning_rate · gradient)
```

Hand-tuned with:
- Fixed learning rate schedule
- Clipping bounds
- Specific group structures

Our agent learns to outperform this through:
- End-to-end learning
- Robustness to assumption violations
- Richer objective functions

## Usage

### Local Training

```bash
# Install dependencies
pip install -r requirements.txt

# Train on single environment with R1 reward
python train.py --num-epochs 100 --output-dir ./results

# Custom configuration
python train.py \
  --num-epochs 200 \
  --reward-type R2 \
  --output-dir ./custom_results
```

The script will:
1. Train PPO agent on standard environment
2. Evaluate on multiple environment families
3. Compare against Yao baseline
4. Generate Pareto frontier of welfare vs fairness
5. Save results, checkpoints, and report

### GPU Training via Modal

```bash
# Install Modal
pip install modal

# Authenticate with Modal
modal token new

# Launch GPU training job
modal run modal_app.py --num-epochs 100 --output-dir ./modal_results

# Evaluate only (skip training)
modal run modal_app.py --eval-only --output-dir ./modal_results
```

Modal provides:
- Automatic GPU allocation (no setup required)
- Serverless execution (pay only for compute time)
- Easy output collection and logging

## Experiments

### Primary Evaluation

Compare RL agent vs Yao baseline on **three metrics**:

1. **Aggregate Welfare**: Total utility across all users
2. **Fairness Gap**: Difference between best- and worst-served groups  
3. **Convergence Speed**: Epochs to reach stable equilibrium

### Stress Testing

Test generalization by training on randomized distribution of environment families:

- Mix creator types at training time
- Expose to overlapping user clusters
- Handle non-stationary preferences

Evaluate how well agent generalizes to each distribution.

### Reward Ablation

Test three reward formulations on same environment:
- **R1 vs R2/R3**: Does learning beat hand-derived rule?
- **R2 vs R3**: Spread vs worst-case fairness?
- **Pareto frontier**: Welfare vs fairness tradeoff with varying λ

## Stretch Extensions

### 1. Provider-Side Viability Dynamics

Add survival thresholds to simulator:
- Creators with utility < τ exit platform
- Agent receives bonus for keep viable creators
- Tests long-horizon ecosystem viability

### 2. Discrete Provider Selection (Mladenov et al.)

Re-implement provider-side matching problem:
- Per-query provider selection with discrete actions
- Viability constraints (binary keep/drop decisions)
- Deep Q-Learning with action masking
- Benchmark against LP-relaxation solver

This is qualitatively harder due to sparse rewards:
- Each step is one query (small signal)
- Viability resolved only at epoch boundary (hundreds of steps)
- May require reward shaping or intrinsic motivation

## Key Results (Expected)

1. **RL agent matches closed-form rule on standard benchmark** → separates learning from objective changes

2. **RL agent substantially outperforms on stress tests** → robust to violations of derivation assumptions

3. **R2/R3 achieve better fairness than R1** → richer objectives improve ecosystem diversity

4. **Pareto frontier shows welfare-fairness tradeoff** → platform can choose operating point

## Files and Outputs

### Training Outputs

```
results/
├── checkpoints/
│   └── agent_standard_R1.pt        # Trained model weights
├── training_stats.json             # Episode rewards and metrics
├── comparison_report.txt            # Comparison vs baseline (human-readable)
├── comparison_results.json          # Structured comparison results
└── pareto_frontier.json             # Welfare-fairness tradeoff curve
```

### Report Example

The comparison report shows (for each environment family):
```
STANDARD
- avg_welfare: RL=250.4, Baseline=245.1, Δ=+5.3 (+2.2%)
- avg_fairness_gap: RL=1.2, Baseline=2.4, Δ=+1.2 (+50% improvement)
- avg_spread: RL=0.8, Baseline=1.5, Δ=+0.7 (+47% improvement)
```

## Configuration

Key parameters in `config.py`:

```python
EMBEDDING_DIM = 16                    # Content embedding dimension
NUM_USER_GROUPS = 18                  # G: number of user groups
NUM_CREATORS = 50                     # N: number of creators
LOCAL_SEARCH_STEPS = 10               # K: creator equilibration steps

LEARNING_RATE = 3e-4                  # Actor/Critic LR
PPO_CLIP_RATIO = 0.2                  # PPO objective clipping
FAIRNESS_LAMBDA = 0.1                 # λ: fairness penalty weight

ACTOR_HIDDEN_DIMS = [256, 256]        # Neural network architecture
CRITIC_HIDDEN_DIMS = [256, 256]
```

Edit these to run ablations on network size, embedding dimension, creator count, etc.

## Advanced: Custom Reward Functions

Create new reward in `rewards.py`:

```python
class RewardComputer:
    def _reward_r5(self, group_utilities: np.ndarray) -> float:
        """Custom reward: minimize Gini coefficient."""
        sorted_u = np.sort(group_utilities)
        n = len(sorted_u)
        gini = (2 * np.sum(np.arange(1, n+1) * sorted_u)) / (n * np.sum(sorted_u)) - (n + 1) / n
        return np.sum(group_utilities) - self.fairness_lambda * gini
```

Then train agent with `--reward-type R5`.

## Dependencies

- **PyTorch** (>=1.10.0): Neural networks and autograd
- **NumPy** (>=1.21.0): Numerical computation
- **Matplotlib**: Visualization
- **scikit-learn**: Utilities
- **Modal** (>=0.55.0): GPU job scheduling

## References

1. **Yao et al. (KDD 2024)** - "Intervention Policy to Maximize Welfare in Recommendation System"
   - Proposes hand-derived multiplicative weight-update rule
   - Tests on MovieLens-1m and Instagram Reels
   
2. **Mladenov et al. (ICML 2020)** - "Provider-Side Fairness in Content Recommendation"
   - LP-relaxation solver for viability constraints
   - Cites RL as future work direction

## Future Work

1. **Hierarchical RL**: Separate fast (creator) and slow (platform) optimization timescales
2. **Multi-Agent RL**: Multiple competing platforms learning simultaneously
3. **Transfer Learning**: Pre-train on synthetic data, fine-tune on real platforms
4. **Inverse RL**: Learn true platform objectives from logged user behavior
5. **Causal Analysis**: Understand which state features drive policy decisions

## License

This is a research project. Use for academic purposes.

## Contact

For questions or contributions, please open an issue.
