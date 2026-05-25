"""PPO-based Actor-Critic agent for learning weight adjustment policy."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
from typing import Tuple, Dict, List
import config as cfg


class Actor(nn.Module):
    """Actor network: outputs policy over weight adjustments."""
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = None):
        """
        Initialize actor network.
        
        Args:
            state_dim: Dimension of observation space
            action_dim: Dimension of action space (number of groups)
            hidden_dims: List of hidden layer dimensions
        """
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = cfg.ACTOR_HIDDEN_DIMS
        
        self.action_dim = action_dim
        
        # Build network layers
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        self.backbone = nn.Sequential(*layers)
        
        # Output heads for mean and log-std of Gaussian policy
        self.mu_head = nn.Linear(prev_dim, action_dim)
        self.log_std_head = nn.Linear(prev_dim, action_dim)
        
        # Initialize log_std to reasonable value (std ≈ 0.5)
        self.log_std_head.weight.data.fill_(0.0)
        self.log_std_head.bias.data.fill_(-0.5)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass: compute policy mean and std for given state.
        
        Args:
            state: (batch_size, state_dim)
            
        Returns:
            mu: (batch_size, action_dim) - mean of policy
            std: (batch_size, action_dim) - standard deviation (always positive)
        """
        features = self.backbone(state)
        mu = self.mu_head(features)
        log_std = self.log_std_head(features)
        std = torch.exp(log_std)
        return mu, std
    
    def sample(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample action from policy and compute log-probability.
        
        Args:
            state: (batch_size, state_dim)
            
        Returns:
            action: (batch_size, action_dim) - sampled action
            log_prob: (batch_size,) - log-probability of action
        """
        mu, std = self.forward(state)
        dist = Normal(mu, std)
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob
    
    def evaluate(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log-probability of given action under current policy.
        
        Args:
            state: (batch_size, state_dim)
            action: (batch_size, action_dim)
            
        Returns:
            log_prob: (batch_size,) - log-probability
            entropy: (batch_size,) - policy entropy
        """
        mu, std = self.forward(state)
        dist = Normal(mu, std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


class Critic(nn.Module):
    """Critic network: estimates value of given state."""
    
    def __init__(self, state_dim: int, hidden_dims: List[int] = None):
        """
        Initialize critic network.
        
        Args:
            state_dim: Dimension of observation space
            hidden_dims: List of hidden layer dimensions
        """
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = cfg.CRITIC_HIDDEN_DIMS
        
        # Build network layers
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        self.backbone = nn.Sequential(*layers)
        
        # Value head
        self.value_head = nn.Linear(prev_dim, 1)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: estimate state value.
        
        Args:
            state: (batch_size, state_dim)
            
        Returns:
            value: (batch_size, 1) - estimated value
        """
        features = self.backbone(state)
        value = self.value_head(features)
        return value.squeeze(-1)


class PPOAgent:
    """
    PPO Agent with Actor-Critic architecture for learning weight adjustment policy.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        learning_rate: float = cfg.LEARNING_RATE,
        weight_decay: float = 0.0,
        device: str = "cpu",
    ):
        """
        Initialize PPO agent.
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space (number of groups)
            learning_rate: Learning rate for optimizers
            weight_decay: L2 regularization
            device: "cpu" or "cuda"
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = device
        
        # Networks
        self.actor = Actor(state_dim, action_dim).to(device)
        self.critic = Critic(state_dim).to(device)
        
        # Optimizers
        self.actor_optimizer = optim.Adam(
            self.actor.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        self.critic_optimizer = optim.Adam(
            self.critic.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        
        self.clip_ratio = cfg.PPO_CLIP_RATIO
        self.entropy_coeff = cfg.ENTROPY_COEFF
    
    def select_action(self, state: np.ndarray, training: bool = True) -> np.ndarray:
        """
        Select action given state.
        
        Args:
            state: (state_dim,) observation
            training: If False, use mean action (deterministic)
            
        Returns:
            action: (action_dim,) action vector
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            if training:
                action, _ = self.actor.sample(state_tensor)
            else:
                mu, _ = self.actor.forward(state_tensor)
                action = mu
            
            action = action.squeeze(0).cpu().numpy()
        
        return action
    
    def compute_advantages(
        self,
        rewards: np.ndarray,
        values: np.ndarray,
        dones: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Generalized Advantage Estimation (GAE).
        
        Args:
            rewards: (trajectory_length,) reward at each step
            values: (trajectory_length,) value estimate at each step
            dones: (trajectory_length,) done flags
            
        Returns:
            advantages: (trajectory_length,) advantage estimates
            returns: (trajectory_length,) discounted returns
        """
        advantages = np.zeros_like(rewards, dtype=np.float32)
        gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0  # Terminal state
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + cfg.GAMMA * next_value * (1 - dones[t]) - values[t]
            gae = delta + cfg.GAMMA * cfg.GAE_LAMBDA * (1 - dones[t]) * gae
            advantages[t] = gae
        
        returns = advantages + values
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def update(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        old_log_probs: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
    ):
        """
        Update actor and critic networks using PPO.
        
        Args:
            states: (trajectory_length, state_dim) observations
            actions: (trajectory_length, action_dim) actions taken
            old_log_probs: (trajectory_length,) log-probs of actions under old policy
            advantages: (trajectory_length,) advantage estimates
            returns: (trajectory_length,) target values for critic
        """
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.FloatTensor(actions).to(self.device)
        old_log_probs_tensor = torch.FloatTensor(old_log_probs).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        
        # Train for multiple epochs
        for _ in range(cfg.PPO_EPOCHS):
            # Sample mini-batches
            num_samples = len(states)
            indices = np.arange(num_samples)
            np.random.shuffle(indices)
            
            for batch_start in range(0, num_samples, cfg.BATCH_SIZE):
                batch_indices = indices[batch_start : batch_start + cfg.BATCH_SIZE]
                
                # Get batch data
                batch_states = states_tensor[batch_indices]
                batch_actions = actions_tensor[batch_indices]
                batch_old_log_probs = old_log_probs_tensor[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                
                # Actor update
                log_probs, entropy = self.actor.evaluate(batch_states, batch_actions)
                
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = (
                    torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio)
                    * batch_advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean()
                actor_loss = actor_loss - self.entropy_coeff * entropy.mean()
                
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()
                
                # Critic update
                values = self.critic(batch_states)
                critic_loss = nn.MSELoss()(values, batch_returns)
                
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
    
    def save(self, path: str):
        """Save model checkpoints."""
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
            },
            path,
        )
    
    def load(self, path: str):
        """Load model checkpoints."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
