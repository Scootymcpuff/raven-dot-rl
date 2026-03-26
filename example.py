"""Simple example demonstrating Raven DOT environment usage."""

import numpy as np
from raven_dot_env.dot_env import DOTCoverageEnv


def random_agent_demo():
    """Run a random agent for demonstration."""
    print("Raven DOT RL - Random Agent Demo")
    print("=" * 50)
    
    # Create environment
    env = DOTCoverageEnv()
    
    # Reset environment
    obs = env.reset(seed=42)
    print(f"Observation shape: {obs.shape}")
    print(f"Action space: {env.action_space}")
    print()
    
    # Run one episode with random actions
    total_reward = 0
    steps = 0
    max_steps = 1000
    
    print(f"Running {max_steps} steps with random actions...")
    print()
    
    for step in range(max_steps):
        # Random action
        action = env.action_space.sample()
        
        # Step environment
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        steps += 1
        
        # Print progress
        if step % 100 == 0:
            coverage = info.get("coverage_percent", 0)
            print(f"Step {step:4d} | Reward: {reward:6.2f} | "
                  f"Total: {total_reward:8.2f} | Coverage: {coverage:5.1f}%")
        
        if terminated or truncated:
            print(f"\nEpisode finished at step {step}")
            print(f"Reason: {'Terminated' if terminated else 'Truncated'}")
            break
    
    # Final statistics
    final_coverage = env.field.get_coverage_percentage()
    print()
    print("=" * 50)
    print(f"Final Statistics:")
    print(f"  Steps: {steps}")
    print(f"  Total Reward: {total_reward:.2f}")
    print(f"  Coverage: {final_coverage:.1f}%")
    print(f"  Final Position: ({env.state.x:.1f}, {env.state.y:.1f})")
    print("=" * 50)
    
    env.close()


def simple_controller_demo():
    """Run with a simple hand-coded controller."""
    print("\nRaven DOT RL - Simple Controller Demo")
    print("=" * 50)
    
    env = DOTCoverageEnv()
    obs = env.reset(seed=42)
    
    total_reward = 0
    
    # Simple lawn-mower pattern controller
    for step in range(500):
        # Extract position from observation (first two elements are normalized x, y)
        x = obs[0] * env.field.size - env.field.size / 2
        y = obs[1] * env.field.size - env.field.size / 2
        
        # Simple strategy: go back and forth
        row_width = 10.0
        row = int((y + env.field.size / 2) / row_width)
        
        if row % 2 == 0:
            # Go right
            target_heading = 0.0
        else:
            # Go left
            target_heading = np.pi
        
        # Current heading (from observation)
        current_heading = np.arctan2(obs[3], obs[2])
        
        # Compute steering to target heading
        heading_error = target_heading - current_heading
        while heading_error > np.pi:
            heading_error -= 2 * np.pi
        while heading_error < -np.pi:
            heading_error += 2 * np.pi
        
        steering = np.clip(heading_error / 0.5, -1, 1)
        throttle = 0.5
        implement = -1.0  # Always down
        
        action = np.array([steering, throttle, implement])
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if step % 100 == 0:
            coverage = info.get("coverage_percent", 0)
            print(f"Step {step:4d} | Coverage: {coverage:5.1f}%")
        
        if terminated or truncated:
            break
    
    print(f"\nController total reward: {total_reward:.2f}")
    print(f"Final coverage: {env.field.get_coverage_percentage():.1f}%")
    print("=" * 50)
    
    env.close()


if __name__ == "__main__":
    # Run demos
    random_agent_demo()
    simple_controller_demo()
    
    print("\nDemo complete!")
    print("\nTo train an RL agent:")
    print("  python train.py --env dot_coverage --num-envs 64")
    print("\nTo visualize:")
    print("  python visualize.py --mode field --save field.png")
