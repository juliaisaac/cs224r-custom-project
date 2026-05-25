#!/usr/bin/env python3
"""
Quick Start Guide - Execute this to verify installation and run examples
"""

import sys
import subprocess
from pathlib import Path


def check_dependencies():
    """Check if all required packages are installed."""
    print("Checking dependencies...")
    
    required = ["numpy", "torch", "matplotlib", "sklearn"]
    missing = []
    
    for package in required:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (missing)")
            missing.append(package)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    print("\nAll dependencies installed!")
    return True


def test_simulator():
    """Test simulator functionality."""
    print("\n" + "="*60)
    print("TEST 1: Simulator Functionality")
    print("="*60)
    
    try:
        from simulator import create_environment
        import numpy as np
        
        print("Creating standard environment...")
        env = create_environment("standard")
        print(f"  ✓ Created simulator with {env.num_creators} creators, {env.num_groups} groups")
        
        print("Running to equilibrium...")
        env.reach_equilibrium(max_steps=5)
        print(f"  ✓ Equilibrium reached at epoch {env.epoch}")
        
        print("Stepping with new weights...")
        new_weights = np.ones(env.num_groups) / env.num_groups
        outcome = env.step(new_weights)
        print(f"  ✓ Step complete. Avg welfare: {np.sum(outcome['group_utilities'])/env.num_groups:.4f}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_rl_agent():
    """Test RL agent functionality."""
    print("\n" + "="*60)
    print("TEST 2: RL Agent (PPO)")
    print("="*60)
    
    try:
        import torch
        from rl_agent import PPOAgent
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        print("Initializing PPO agent...")
        agent = PPOAgent(state_dim=50, action_dim=18, device=device)
        print(f"  ✓ Created actor and critic networks")
        
        print("Testing action selection...")
        import numpy as np
        state = np.random.randn(50).astype(np.float32)
        action = agent.select_action(state, training=True)
        print(f"  ✓ Selected action with shape {action.shape}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_environment():
    """Test RL environment."""
    print("\n" + "="*60)
    print("TEST 3: RL Environment")
    print("="*60)
    
    try:
        from environment import CreatorOptimizationEnv
        
        print("Creating RL environment...")
        env = CreatorOptimizationEnv(
            env_family="standard",
            reward_type="R1",
            max_steps=10,
        )
        print(f"  ✓ State dim: {env.state_dim}, Action dim: {env.action_dim}")
        
        print("Running episode...")
        state = env.reset()
        print(f"  ✓ Initial state shape: {state.shape}")
        
        import numpy as np
        action = np.random.randn(env.action_dim) * 0.1
        state, reward, done, info = env.step(action)
        print(f"  ✓ Step executed. Reward: {reward:.4f}, Welfare: {info['welfare']:.4f}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_rewards():
    """Test reward formulations."""
    print("\n" + "="*60)
    print("TEST 4: Reward Formulations")
    print("="*60)
    
    try:
        from rewards import RewardComputer
        import numpy as np
        
        group_utils = np.array([1.0, 2.0, 1.5, 0.8, 2.2])
        outcome = {"group_utilities": group_utils}
        
        for reward_type in ["R1", "R2", "R3", "R4"]:
            computer = RewardComputer(reward_type, fairness_lambda=0.5)
            reward = computer.compute(outcome)
            print(f"  ✓ {reward_type}: {reward:.4f}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def test_baseline():
    """Test Yao baseline."""
    print("\n" + "="*60)
    print("TEST 5: Yao Baseline")
    print("="*60)
    
    try:
        from baseline import YaoBaseline, AdaptiveYaoBaseline
        import numpy as np
        
        baseline1 = YaoBaseline(num_groups=10)
        baseline2 = AdaptiveYaoBaseline(num_groups=10)
        
        group_utils = np.random.rand(10)
        
        print("Testing fixed learning rate baseline...")
        w1 = baseline1.update(group_utils)
        print(f"  ✓ Updated weights, sum: {np.sum(w1):.4f}")
        
        print("Testing adaptive learning rate baseline...")
        w2 = baseline2.update(group_utils)
        print(f"  ✓ Updated weights, sum: {np.sum(w2):.4f}")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def run_quick_training():
    """Run a quick training example."""
    print("\n" + "="*60)
    print("TEST 6: Quick Training (1 episode)")
    print("="*60)
    
    try:
        import torch
        import numpy as np
        from rl_agent import PPOAgent
        from environment import CreatorOptimizationEnv
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        print("Setting up training...")
        env = CreatorOptimizationEnv(env_family="standard", reward_type="R1", max_steps=10)
        agent = PPOAgent(state_dim=env.state_dim, action_dim=env.action_dim, device=device)
        
        print("Running training episode...")
        state = env.reset()
        
        episode_states = []
        episode_actions = []
        episode_rewards = []
        episode_values = []
        episode_log_probs = []
        
        total_reward = 0.0
        
        for step in range(10):
            action = agent.select_action(state, training=True)
            
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                value = agent.critic(state_tensor).item()
                action_tensor = torch.FloatTensor(action).unsqueeze(0).to(device)
                log_prob, _ = agent.actor.evaluate(state_tensor, action_tensor)
            
            state, reward, done, info = env.step(action)
            
            episode_states.append(state)
            episode_actions.append(action)
            episode_rewards.append(reward)
            episode_values.append(value)
            episode_log_probs.append(log_prob.item())
            total_reward += reward
            
            if done:
                break
        
        print(f"  ✓ Episode complete. Total reward: {total_reward:.4f}")
        
        # Update agent
        print("Updating agent...")
        states = np.array(episode_states)
        actions = np.array(episode_actions)
        rewards = np.array(episode_rewards)
        values = np.array(episode_values)
        old_log_probs = np.array(episode_log_probs)
        dones = np.zeros_like(rewards)
        dones[-1] = 1.0
        
        advantages, returns = agent.compute_advantages(rewards, values, dones)
        agent.update(states, actions, old_log_probs, advantages, returns)
        
        print(f"  ✓ Agent updated successfully")
        
        return True
    except Exception as e:
        print(f"  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("  RL-Based Recommendation Platform Optimization - Quick Start")
    print("="*80)
    
    # Check dependencies
    if not check_dependencies():
        print("\nPlease install missing packages first.")
        return 1
    
    # Run tests
    tests = [
        ("Simulator", test_simulator),
        ("RL Agent", test_rl_agent),
        ("RL Environment", test_environment),
        ("Reward Formulations", test_rewards),
        ("Yao Baseline", test_baseline),
        ("Quick Training", run_quick_training),
    ]
    
    results = []
    for name, test_fn in tests:
        try:
            result = test_fn()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ Unexpected error in {name}: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*80)
    print("  Test Summary")
    print("="*80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {status}: {name}")
    
    print(f"\nResult: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ All tests passed! You're ready to:")
        print("  1. Run examples: python examples.py")
        print("  2. Train locally: python train.py --num-epochs 100")
        print("  3. Train on GPU: modal run modal_app.py --num-epochs 100")
        print("  4. Read the docs: README.md")
        return 0
    else:
        print("\n✗ Some tests failed. Check error messages above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
