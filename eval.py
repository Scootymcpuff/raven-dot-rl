"""Evaluation script for Raven DOT RL environments."""

import argparse
import os

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

from raven_dot_env.dot_env import DOTCoverageEnv, DOTRowFollowEnv, DOTMultiImplementEnv
from raven_dot_env.train import Policy


def evaluate_policy(
    env,
    policy,
    num_episodes: int = 10,
    render: bool = False,
    save_plots: bool = False,
    plot_dir: str = "plots",
):
    """Evaluate a trained policy.
    
    Args:
        env: Environment instance
        policy: Trained policy network
        num_episodes: Number of episodes to evaluate
        render: Whether to render
        save_plots: Whether to save path plots
        plot_dir: Directory to save plots
    
    Returns:
        Dictionary of evaluation metrics
    """
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)
    
    policy.eval()
    
    episode_rewards = []
    episode_lengths = []
    episode_coverages = []
    
    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0
        step = 0
        done = False
        
        # Track path
        path_x = [env.state.x]
        path_y = [env.state.y]
        
        while not done and step < 2000:
            with torch.no_grad():
                obs_tensor = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                action, _, _, _ = policy.get_action_and_value(obs_tensor)
                action = action.squeeze(0).cpu().numpy()
            
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            step += 1
            
            path_x.append(env.state.x)
            path_y.append(env.state.y)
            
            done = terminated or truncated
        
        episode_rewards.append(episode_reward)
        episode_lengths.append(step)
        coverage = info.get("coverage_percent", 0)
        episode_coverages.append(coverage)
        
        print(f"Episode {episode + 1}/{num_episodes} | "
              f"Reward: {episode_reward:.2f} | "
              f"Steps: {step} | "
              f"Coverage: {coverage:.1f}%")
        
        # Plot path
        if save_plots:
            fig, ax = plt.subplots(figsize=(10, 10))
            
            # Plot coverage grid
            coverage_grid = env.field.coverage_grid
            ax.imshow(coverage_grid, origin='lower', cmap='Greens', 
                     extent=[-env.field.size/2, env.field.size/2,
                            -env.field.size/2, env.field.size/2],
                     alpha=0.3)
            
            # Plot path
            ax.plot(path_x, path_y, 'b-', linewidth=1, alpha=0.7, label='Path')
            ax.plot(path_x[0], path_y[0], 'go', markersize=10, label='Start')
            ax.plot(path_x[-1], path_y[-1], 'ro', markersize=10, label='End')
            
            # Plot obstacles
            for obs in env.field.obstacles:
                cx, cy = obs.centroid.x, obs.centroid.y
                radius = np.sqrt(obs.area / np.pi)
                circle = Circle((cx, cy), radius, color='red', alpha=0.5)
                ax.add_patch(circle)
            
            # Plot boundaries
            half = env.field.size / 2
            ax.plot([-half, half, half, -half, -half],
                   [-half, -half, half, half, -half],
                   'k-', linewidth=2)
            
            ax.set_xlim(-half - 5, half + 5)
            ax.set_ylim(-half - 5, half + 5)
            ax.set_aspect('equal')
            ax.legend()
            ax.set_title(f"Episode {episode + 1} | Coverage: {coverage:.1f}%")
            ax.set_xlabel("X (meters)")
            ax.set_ylabel("Y (meters)")
            
            plt.tight_layout()
            plt.savefig(os.path.join(plot_dir, f"episode_{episode + 1}.png"), dpi=150)
            plt.close()
    
    # Summary statistics
    print(f"\n{'='*50}")
    print(f"Evaluation Summary ({num_episodes} episodes)")
    print(f"{'='*50}")
    print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Mean Length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(f"Mean Coverage: {np.mean(episode_coverages):.1f}% ± {np.std(episode_coverages):.1f}%")
    print(f"Max Coverage: {np.max(episode_coverages):.1f}%")
    print(f"{'='*50}")
    
    return {
        "episode_rewards": episode_rewards,
        "episode_lengths": episode_lengths,
        "episode_coverages": episode_coverages,
        "mean_reward": np.mean(episode_rewards),
        "mean_coverage": np.mean(episode_coverages),
    }


def load_policy(checkpoint_path: str, obs_dim: int, action_dim: int, device: str = "cpu"):
    """Load trained policy from checkpoint."""
    policy = Policy(obs_dim, action_dim)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    policy.load_state_dict(checkpoint["policy_state"])
    policy.to(device)
    return policy


def main():
    parser = argparse.ArgumentParser(description="Evaluate Raven DOT RL policy")
    parser.add_argument("--env", type=str, default="dot_coverage",
                        choices=["dot_coverage", "dot_row_follow", "dot_multi_implement"],
                        help="Environment to evaluate")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to checkpoint file")
    parser.add_argument("--num-episodes", type=int, default=10,
                        help="Number of episodes")
    parser.add_argument("--render", action="store_true",
                        help="Render episodes")
    parser.add_argument("--save-plots", action="store_true",
                        help="Save path plots")
    parser.add_argument("--plot-dir", type=str, default="plots",
                        help="Directory to save plots")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device (cuda/cpu)")
    
    args = parser.parse_args()
    
    # Create environment
    if args.env == "dot_coverage":
        env = DOTCoverageEnv()
    elif args.env == "dot_row_follow":
        env = DOTRowFollowEnv()
    else:
        env = DOTMultiImplementEnv()
    
    # Load policy
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    print(f"Loading policy from {args.checkpoint}")
    policy = load_policy(args.checkpoint, obs_dim, action_dim, args.device)
    
    # Evaluate
    results = evaluate_policy(
        env,
        policy,
        num_episodes=args.num_episodes,
        render=args.render,
        save_plots=args.save_plots,
        plot_dir=args.plot_dir,
    )
    
    env.close()


if __name__ == "__main__":
    main()
