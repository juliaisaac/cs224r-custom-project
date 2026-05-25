# Project Index

**RL-Based Recommendation Platform Optimization**

Complete implementation of learning-based intervention policies for recommendation platforms. This project discovers optimal weight-adjustment rules end-to-end using reinforcement learning, removing the need for hand-derived closed-form solutions under restrictive assumptions.

## Quick Links

- **Start Here**: [GETTING_STARTED.md](GETTING_STARTED.md)
- **Full Documentation**: [README.md](README.md)
- **Technical Details**: [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)
- **Verify Installation**: `python quick_start.py`
- **Run Examples**: `python examples.py`
- **Train Model**: `python train.py --num-epochs 100`
- **GPU Training**: `modal run modal_app.py`

## Files Overview

### Documentation (4 files)
- **README.md** - Complete project guide, architecture, usage instructions
- **GETTING_STARTED.md** - Quick start guide, common tasks, troubleshooting
- **IMPLEMENTATION_SUMMARY.md** - Technical implementation details, design decisions
- **INDEX.md** (this file) - Directory of all files

### Core Modules (10 files)

**Configuration & Utilities**
- `config.py` - Centralized hyperparameters and settings

**Simulation & Environment**
- `simulator.py` - Creator-user dynamics simulator with multiple behavior types
- `environment.py` - OpenAI Gym-like RL environment wrapper

**Reinforcement Learning**
- `rl_agent.py` - PPO Actor-Critic agent with continuous actions

**Rewards & Baselines**
- `rewards.py` - Four reward formulations (R1, R2, R3, R4)
- `baseline.py` - Yao et al. closed-form weight-update baseline

**Evaluation & Analysis**
- `evaluation.py` - Metrics, comparisons, Pareto frontier analysis
- `stretch_viability.py` - Provider viability dynamics (stretch goal)

**Training & Execution**
- `train.py` - Local training script with full pipeline
- `modal_app.py` - GPU training via Modal serverless compute

### Examples & Verification (2 files)
- `examples.py` - 6 runnable examples demonstrating all features
- `quick_start.py` - Installation verification and basic testing

### Dependencies
- `requirements.txt` - Python package dependencies

## File Statistics

| Category | Count | Approx. Lines |
|----------|-------|---------------|
| Documentation | 4 | 2,000+ |
| Core Modules | 10 | 3,500+ |
| Examples & Tests | 2 | 750+ |
| Total | 16 | 6,500+ |

## Key Features

### ✅ Core Capabilities
- Multi-agent simulator with 3 creator behavior types
- PPO reinforcement learning with Actor-Critic architecture
- 4 reward formulations testing learning vs fairness objectives
- Yao et al. baseline for apples-to-apples comparison
- Comprehensive evaluation framework with multiple metrics

### ✅ Robustness Testing
- 4 environment families testing different assumption violations
- Heterogeneous creator populations
- Non-orthogonal user distributions
- Non-stationary preference dynamics

### ✅ Training Infrastructure
- Local CPU training support
- GPU training via Modal (serverless, pay-as-you-go)
- Checkpoint saving and loading
- Training statistics and logging

### ✅ Analysis Tools
- Side-by-side comparison vs baseline
- Pareto frontier generation (welfare vs fairness)
- Reward formulation ablation
- State feature importance analysis

### ✅ Stretch Extensions
- Creator viability dynamics with survival thresholds
- Ecosystem diversity incentives
- Provider-side fairness from Mladenov et al.

## Getting Started (3 Steps)

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Verify
```bash
python quick_start.py
```

### 3. Run
```bash
# Try examples
python examples.py

# Train locally (50 epochs)
python train.py --num-epochs 50

# Or train on GPU
modal run modal_app.py --num-epochs 100
```

## Project Structure

```
/Users/juliaisaac/custom project/
├── [Documentation]
│   ├── README.md                    # Main project documentation
│   ├── GETTING_STARTED.md          # Quick start guide
│   ├── IMPLEMENTATION_SUMMARY.md   # Technical details
│   └── INDEX.md                     # This file
│
├── [Configuration]
│   └── config.py                    # All hyperparameters
│
├── [Core Simulator]
│   ├── simulator.py                 # Creator-user dynamics
│   └── environment.py               # RL environment wrapper
│
├── [Reinforcement Learning]
│   └── rl_agent.py                 # PPO Actor-Critic agent
│
├── [Rewards & Baselines]
│   ├── rewards.py                   # R1, R2, R3, R4 formulations
│   └── baseline.py                  # Yao et al. closed-form rule
│
├── [Evaluation]
│   ├── evaluation.py                # Metrics & comparisons
│   └── stretch_viability.py         # Viability dynamics extension
│
├── [Training]
│   ├── train.py                     # Local training script
│   └── modal_app.py                 # GPU training via Modal
│
├── [Examples & Verification]
│   ├── examples.py                  # 6 working examples
│   └── quick_start.py               # Installation test
│
└── [Dependencies]
    └── requirements.txt             # Python packages
```

## Experiment Ideas

### Quick (~5 minutes)
```bash
python examples.py
```
Runs all 6 examples demonstrating each feature.

### Medium (~30 minutes)
```bash
python train.py --num-epochs 50 --output-dir ./results
```
Trains agent on all environments, compares against baseline, generates Pareto frontier.

### Full (~2 hours on GPU)
```bash
modal run modal_app.py --num-epochs 200
```
Extended training on GPU with more episodes and environment families.

### Custom Experiments
Modify config.py to test:
- Different architectures (change ACTOR_HIDDEN_DIMS)
- Different rewards (R1 vs R2 vs combination)
- Different environments (heterogeneous creators, non-orthogonal users)
- Different creator counts or group counts
- Fairness-welfare tradeoffs (change FAIRNESS_LAMBDA)

## Key Results

Expected outcomes when you run training:

1. **RL matches baseline on standard environment** (R1)
   - Validates learning signal is meaningful
   
2. **RL outperforms on stress tests** (heterogeneous/non-orthogonal/non-stationary)
   - Shows robustness vs hand-derived rule
   
3. **R2/R3 improve fairness** (lower fairness_gap, higher spread)
   - Demonstrates richer objectives work
   
4. **Pareto frontier** shows welfare-fairness tradeoff
   - Platform can choose operating point
   
5. **Viability bonus** preserves creator diversity
   - Stretch goal: ecosystem health maintained

## Technical Highlights

**Actor-Critic Architecture**
- Actor: Maps state → (μ, σ) for Gaussian policy over weight adjustments
- Critic: Maps state → value estimate for advantage computation
- Both use identical 256-256 hidden layer dimensions

**PPO Training**
- Clipped objective prevents excessive policy updates
- Entropy regularization encourages exploration
- GAE advantages reduce variance in gradient estimates
- Mini-batch training with shuffling

**State Space Engineering**
- Weights w: Current control vector
- Utilities ū_g: Outcome signals from creators
- Populations n_g: Context on group importance  
- Creator histogram: Compressed ecosystem summary
- Total: ~72 dimensions (NUM_GROUPS×3 + histogram_bins)

**Action Space**
- Continuous: a ∈ ℝ^G
- Mapped to weights: w_new = w_old ⊙ exp(a)
- Preserves multiplicative structure of Yao et al.

**Reward Formulations**
- R1: Pure welfare (baseline)
- R2: Welfare - λ·std(u) (spread fairness)
- R3: Welfare - λ·(max(u) - min(u)) (worst-case fairness)
- R4: Welfare with both penalties (combined)

## Dependencies

- **PyTorch** (>=1.10.0) - Neural networks and autograd
- **NumPy** (>=1.21.0) - Numerical computation
- **Matplotlib** - Visualization
- **scikit-learn** - Utilities
- **Modal** (>=0.55.0) - Serverless GPU compute

Install all with: `pip install -r requirements.txt`

## References

1. **Yao et al. (KDD 2024)** - Multiplicative weight-update rule for creator-user matching
2. **Mladenov et al. (ICML 2020)** - Provider viability constraints and LP-relaxation solvers
3. **OpenAI PPO** - Proximal Policy Optimization algorithm (Schulman et al. 2017)

## Support & Help

1. **Installation issues**: Run `python quick_start.py` to diagnose
2. **Understanding architecture**: Read [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)
3. **Getting started**: Read [GETTING_STARTED.md](GETTING_STARTED.md)
4. **Full documentation**: Read [README.md](README.md)
5. **Code examples**: Run `python examples.py`

## Future Extensions

Potential research directions:
- Multi-agent RL with competing platforms
- Hierarchical RL separating creator and platform timescales
- Transfer learning across different user distributions
- Inverse RL inferring true platform objectives
- Causal analysis of policy decisions

---

**Ready to start?** → [GETTING_STARTED.md](GETTING_STARTED.md)

**Want the full story?** → [README.md](README.md)

**Need technical details?** → [IMPLEMENTATION_SUMMARY.md](IMPLEMENTATION_SUMMARY.md)
