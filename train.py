"""Training script for Raven DOT RL environments."""

import argparse
import os
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

# Try to import PufferLib
try:
    import pufferlib
    from pufferlib.environments import GymnasiumPufferEnv
    from pufferlib.frameworks import cleanrl
    from pufferlib.vector import Serial, Multiprocessing
    from pufferlib import PufferEnv
    HAS_PUFFERLIB = True
except ImportError:
    HAS_PUFFERLIB = False
    print("Warning: PufferLib not installed. Using basic training loop.")

from raven_dot_env.dot_env import DOTCoverageEnv, DOTRowFollowEnv, DOTMultiImplementEnv
from raven_dot_env.config import DOTConfig


# Simple policy network
class Policy(nn.Module):
    """Simple MLP policy for DOT environment."""
    
    def __init__(self, obs_dim, action_dim, hidden_dim=256):
        super().__init__()
        
        # Shared feature extractor
        self.feature_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),  # Output in [-1, 1]
        )
        
        # Critic head (value)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
    
    def forward(self, obs):
        features = self.feature_net(obs)
        action = self.actor(features)
        value = self.critic(features)
        return action, value
    
    def get_value(self, obs):
        features = self.feature_net(obs)
        return self.critic(features)
    
    def get_action_and_value(self, obs, action=None):
        features = self.feature_net(obs)
        action_mean = self.actor(features)
        value = self.critic(features)
        
        # Add exploration noise
        action_std = 0.1
        dist = torch.distributions.Normal(action_mean, action_std)
        
        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        
        return action, log_prob, entropy, value


def make_env(env_name: str, seed: int = 0):
    """Create environment instance."""
    if env_name == "dot_coverage":
        env = DOTCoverageEnv()
    elif env_name == "dot_row_follow":
        env = DOTRowFollowEnv()
    elif env_name == "dot_multi_implement":
        env = DOTMultiImplementEnv()
    else:
        raise ValueError(f"Unknown environment: {env_name}")
    
    env.reset(seed=seed)
    return env


def train_pufferlib(
    env_name: str = "dot_coverage",
    num_envs: int = 64,
    num_steps: int = 128,
    total_timesteps: int = 10_000_000,
    learning_rate: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_coef: float = 0.2,
    ent_coef: float = 0.01,
    vf_coef: float = 0.5,
    max_grad_norm: float = 0.5,
    update_epochs: int = 4,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    save_dir: str = "checkpoints",
    log_interval: int = 10,
):
    """Train using PufferLib's PPO implementation."""
    
    if not HAS_PUFFERLIB:
        raise ImportError("PufferLib is required for this training mode.")
    
    print(f"Training {env_name} with PufferLib")
    print(f"Device: {device}")
    print(f"Environments: {num_envs}")
    print(f"Total timesteps: {total_timesteps:,}")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Create vectorized environment
    env_fns = [lambda i=i: make_env(env_name, seed=i) for i in range(num_envs)]
    
    try:
        envs = Multiprocessing(env_fns, num_workers=8)
    except:
        print("Falling back to serial vectorization")
        envs = Serial(env_fns)
    
    # Get observation and action dimensions
    obs_dim = envs.observation_space.shape[0]
    action_dim = envs.action_space.shape[0]
    
    print(f"Observation dim: {obs_dim}, Action dim: {action_dim}")
    
    # Create policy
    policy = Policy(obs_dim, action_dim).to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=learning_rate)
    
    # Storage
    obs = torch.zeros((num_steps, num_envs, obs_dim), dtype=torch.float32, device=device)
    actions = torch.zeros((num_steps, num_envs, action_dim), dtype=torch.float32, device=device)
    logprobs = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
    rewards = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
    dones = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
    values = torch.zeros((num_steps, num_envs), dtype=torch.float32, device=device)
    
    # Initialize
    next_obs, _ = envs.reset() if hasattr(envs, 'reset') else (envs.reset(), {})
    next_obs = torch.tensor(next_obs, dtype=torch.float32, device=device)
    next_done = torch.zeros(num_envs, dtype=torch.float32, device=device)
    
    num_updates = total_timesteps // (num_envs * num_steps)
    
    for update in range(1, num_updates + 1):
        # Collect rollouts
        for step in range(num_steps):
            obs[step] = next_obs
            dones[step] = next_done
            
            with torch.no_grad():
                action, logprob, _, value = policy.get_action_and_value(next_obs)
                values[step] = value.flatten()
            
            actions[step] = action
            logprobs[step] = logprob
            
            # Step environment
            next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminated, truncated)
            
            rewards[step] = torch.tensor(reward, dtype=torch.float32, device=device)
            next_obs = torch.tensor(next_obs, dtype=torch.float32, device=device)
            next_done = torch.tensor(next_done, dtype=torch.float32, device=device)
        
        # Compute advantages
        with torch.no_grad():
            next_value = policy.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards, device=device)
            lastgaelam = 0
            
            for t in reversed(range(num_steps)):
                if t == num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                
                delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            
            returns = advantages + values
        
        # Flatten batch
        b_obs = obs.reshape((-1, obs_dim))
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1, action_dim))
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
        
        # Update policy
        batch_size = num_envs * num_steps
        minibatch_size = batch_size // 4
        
        for epoch in range(update_epochs):
            indices = torch.randperm(batch_size, device=device)
            
            for start in range(0, batch_size, minibatch_size):
                end = start + minibatch_size
                mb_indices = indices[start:end]
                
                _, newlogprob, entropy, newvalue = policy.get_action_and_value(
                    b_obs[mb_indices], b_actions[mb_indices]
                )
                
                logratio = newlogprob - b_logprobs[mb_indices]
                ratio = logratio.exp()
                
                mb_advantages = b_advantages[mb_indices]
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
                
                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                
                # Value loss
                newvalue = newvalue.view(-1)
                v_loss = 0.5 * ((newvalue - b_returns[mb_indices]) ** 2).mean()
                
                # Entropy loss
                entropy_loss = entropy.mean()
                
                # Total loss
                loss = pg_loss - ent_coef * entropy_loss + vf_coef * v_loss
                
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
                optimizer.step()
        
        # Logging
        if update % log_interval == 0:
            mean_reward = rewards.mean().item()
            mean_value = values.mean().item()
            
            print(f"Update {update}/{num_updates} | "
                  f"Reward: {mean_reward:.3f} | "
                  f"Value: {mean_value:.3f} | "
                  f"Steps: {update * num_envs * num_steps:,}")
        
        # Save checkpoint
        if update % 100 == 0:
            checkpoint_path = os.path.join(save_dir, f"{env_name}_step{update * num_envs * num_steps}.pt")
            torch.save({
                "policy_state": policy.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "update": update,
            }, checkpoint_path)
            print(f"Saved checkpoint to {checkpoint_path}")
    
    # Final save
    final_path = os.path.join(save_dir, f"{env_name}_final.pt")
    torch.save({
        "policy_state": policy.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "update": num_updates,
    }, final_path)
    print(f"Training complete! Saved to {final_path}")
    
    envs.close()


def train_basic(
    env_name: str = "dot_coverage",
    num_episodes: int = 1000,
    max_steps: int = 1000,
):
    """Basic training loop without PufferLib."""
    env = make_env(env_name)
    
    print(f"Training {env_name} (basic mode)")
    print(f"Episodes: {num_episodes}")
    
    episode_rewards = []
    
    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0
        
        for step in range(max_steps):
            # Random action (for demo)
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            
            if terminated or truncated:
                break
        
        episode_rewards.append(episode_reward)
        
        if episode % 10 == 0:
            mean_reward = np.mean(episode_rewards[-10:])
            coverage = info.get("coverage_percent", 0)
            print(f"Episode {episode} | Reward: {episode_reward:.2f} | "
                  f"Mean(10): {mean_reward:.2f} | Coverage: {coverage:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Train Raven DOT RL agent")
    parser.add_argument("--env", type=str, default="dot_coverage",
                        choices=["dot_coverage", "dot_row_follow", "dot_multi_implement"],
                        help="Environment to train")
    parser.add_argument("--num-envs", type=int, default=64,
                        help="Number of parallel environments")
    parser.add_argument("--num-steps", type=int, default=128,
                        help="Steps per rollout")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000,
                        help="Total training steps")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device (cuda/cpu)")
    parser.add_argument("--save-dir", type=str, default="checkpoints",
                        help="Checkpoint directory")
    parser.add_argument("--basic", action="store_true",
                        help="Use basic training loop (no PufferLib)")
    
    args = parser.parse_args()
    
    # Determine device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"Raven DOT RL Training")
    print(f"=" * 50)
    
    if args.basic or not HAS_PUFFERLIB:
        train_basic(args.env)
    else:
        train_pufferlib(
            env_name=args.env,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            total_timesteps=args.total_timesteps,
            learning_rate=args.lr,
            device=device,
            save_dir=args.save_dir,
        )


if __name__ == "__main__":
    main()
