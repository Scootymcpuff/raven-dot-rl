"""Visualization tools for Raven DOT simulation."""

import argparse
import os
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.patches as mpatches

from raven_dot_env.dot_env import DOTCoverageEnv, DOTRowFollowEnv, DOTMultiImplementEnv
from raven_dot_env.field import Field


def plot_field(
    field: Field,
    robot_path: List[Tuple[float, float]] = None,
    show_coverage: bool = True,
    show_grid: bool = False,
    title: str = "Raven DOT Field",
    save_path: str = None,
):
    """Plot field with optional robot path.
    
    Args:
        field: Field object
        robot_path: List of (x, y) positions
        show_coverage: Whether to show coverage heatmap
        show_grid: Whether to show grid lines
        title: Plot title
        save_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 12))
    
    half = field.size / 2
    
    # Plot coverage grid
    if show_coverage:
        coverage = field.coverage_grid
        im = ax.imshow(coverage, origin='lower', cmap='YlGn',
                       extent=[-half, half, -half, half],
                       alpha=0.6, vmin=0, vmax=1)
        plt.colorbar(im, ax=ax, label='Coverage')
    
    # Plot obstacles
    for obs in field.obstacles:
        cx, cy = obs.centroid.x, obs.centroid.y
        radius = np.sqrt(obs.area / np.pi)
        circle = Circle((cx, cy), radius, color='red', alpha=0.5, label='Obstacle')
        ax.add_patch(circle)
    
    # Plot row pattern if applicable
    if field.row_pattern:
        rows = field.row_pattern.get_row_lines()
        for row in rows:
            x, y = row.xy
            ax.plot(x, y, 'g--', linewidth=0.5, alpha=0.5)
    
    # Plot boundary
    ax.plot([-half, half, half, -half, -half],
           [-half, -half, half, half, -half],
           'k-', linewidth=2, label='Boundary')
    
    # Plot robot path
    if robot_path:
        path_x = [p[0] for p in robot_path]
        path_y = [p[1] for p in robot_path]
        ax.plot(path_x, path_y, 'b-', linewidth=1.5, alpha=0.7, label='Path')
        ax.plot(path_x[0], path_y[0], 'go', markersize=12, label='Start')
        ax.plot(path_x[-1], path_y[-1], 'ro', markersize=12, label='End')
    
    # Grid lines
    if show_grid:
        ax.grid(True, alpha=0.3)
        ax.set_xticks(np.arange(-half, half + 1, 10))
        ax.set_yticks(np.arange(-half, half + 1, 10))
    
    ax.set_xlim(-half - 5, half + 5)
    ax.set_ylim(-half - 5, half + 5)
    ax.set_aspect('equal')
    ax.set_xlabel("X (meters)", fontsize=12)
    ax.set_ylabel("Y (meters)", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_coverage_pattern(
    field_size: float = 100.0,
    implement_width: float = 12.0,
    pattern: str = "lawn_mower",
    save_path: str = None,
):
    """Visualize different coverage patterns.
    
    Args:
        field_size: Size of field
        implement_width: Width of implement
        pattern: Pattern type ("lawn_mower", "spiral")
        save_path: Path to save figure
    """
    from raven_dot_env.navigation import PathPlanner
    
    # Generate waypoints
    waypoints = PathPlanner.generate_coverage_waypoints(
        field_size, implement_width, pattern
    )
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 12))
    
    half = field_size / 2
    
    # Field boundary
    ax.plot([-half, half, half, -half, -half],
           [-half, -half, half, half, -half],
           'k-', linewidth=2)
    
    # Coverage strips (visualize implement width)
    padding = 5.0
    half_inner = half - padding
    num_passes = int((field_size - 2 * padding) / implement_width)
    
    for i in range(num_passes):
        x = -half_inner + i * implement_width + implement_width / 2
        rect = Rectangle((x - implement_width/2, -half_inner),
                         implement_width, field_size - 2 * padding,
                         facecolor='lightgreen', alpha=0.3, edgecolor='green')
        ax.add_patch(rect)
    
    # Path
    path_x = [p[0] for p in waypoints]
    path_y = [p[1] for p in waypoints]
    ax.plot(path_x, path_y, 'b-o', linewidth=1.5, markersize=3,
            alpha=0.7, label='Path')
    ax.plot(path_x[0], path_y[0], 'go', markersize=10, label='Start')
    
    ax.set_xlim(-half - 5, half + 5)
    ax.set_ylim(-half - 5, half + 5)
    ax.set_aspect('equal')
    ax.set_xlabel("X (meters)", fontsize=12)
    ax.set_ylabel("Y (meters)", fontsize=12)
    ax.set_title(f"Coverage Pattern: {pattern}", fontsize=14)
    ax.legend(loc='upper right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    
    plt.close()


def create_animation(
    env,
    num_steps: int = 500,
    interval: int = 50,
    save_path: str = "raven_dot_animation.gif",
):
    """Create animated visualization of robot operation.
    
    Args:
        env: Environment instance
        num_steps: Number of steps to animate
        interval: Milliseconds between frames
        save_path: Path to save animation
    """
    obs = env.reset()
    
    fig, ax = plt.subplots(figsize=(10, 10))
    
    half = env.field.size / 2
    
    # Initialize plot elements
    coverage_im = ax.imshow(np.zeros_like(env.field.coverage_grid),
                            origin='lower', cmap='YlGn',
                            extent=[-half, half, -half, half],
                            alpha=0.6, vmin=0, vmax=1)
    
    path_line, = ax.plot([], [], 'b-', linewidth=1.5, alpha=0.7)
    robot_dot, = ax.plot([], [], 'ro', markersize=10)
    heading_arrow = None
    
    # Boundary
    ax.plot([-half, half, half, -half, -half],
           [-half, -half, half, half, -half],
           'k-', linewidth=2)
    
    ax.set_xlim(-half - 5, half + 5)
    ax.set_ylim(-half - 5, half + 5)
    ax.set_aspect('equal')
    ax.set_title("Raven DOT Operation", fontsize=14)
    
    path_x, path_y = [], []
    
    def init():
        path_line.set_data([], [])
        robot_dot.set_data([], [])
        return path_line, robot_dot
    
    def update(frame):
        nonlocal heading_arrow
        
        # Step environment
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        # Update path
        path_x.append(env.state.x)
        path_y.append(env.state.y)
        path_line.set_data(path_x, path_y)
        
        # Update robot position
        robot_dot.set_data([env.state.x], [env.state.y])
        
        # Update coverage
        coverage_im.set_array(env.field.coverage_grid)
        
        # Update title with stats
        coverage_pct = env.field.get_coverage_percentage()
        ax.set_title(f"Raven DOT | Step: {frame} | Coverage: {coverage_pct:.1f}%", fontsize=14)
        
        return path_line, robot_dot, coverage_im
    
    anim = FuncAnimation(fig, update, frames=num_steps,
                         init_func=init, blit=True, interval=interval)
    
    # Save
    if save_path.endswith('.gif'):
        writer = PillowWriter(fps=20)
        anim.save(save_path, writer=writer)
    else:
        anim.save(save_path, fps=20)
    
    print(f"Saved animation to {save_path}")
    plt.close()


def plot_reward_curves(
    log_file: str = None,
    rewards: List[float] = None,
    save_path: str = None,
):
    """Plot training reward curves.
    
    Args:
        log_file: Path to log file (optional)
        rewards: List of rewards (optional)
        save_path: Path to save figure
    """
    if log_file:
        # Load from log file
        rewards = []
        with open(log_file, 'r') as f:
            for line in f:
                if 'reward' in line.lower():
                    # Parse reward from log line
                    try:
                        parts = line.split()
                        for i, part in enumerate(parts):
                            if part.lower() == 'reward:':
                                rewards.append(float(parts[i+1]))
                                break
                    except:
                        pass
    
    if not rewards:
        print("No reward data provided")
        return
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # Raw rewards
    ax1.plot(rewards, alpha=0.3, label='Raw')
    
    # Moving average
    window = min(100, len(rewards) // 10)
    if window > 1:
        smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax1.plot(range(window-1, len(rewards)), smoothed, 
                linewidth=2, label=f'Moving Avg ({window})')
    
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Training Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Cumulative average
    cumavg = np.cumsum(rewards) / np.arange(1, len(rewards) + 1)
    ax2.plot(cumavg, linewidth=2, color='green')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Cumulative Average Reward')
    ax2.set_title('Cumulative Average Reward')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_sensors(
    env,
    save_path: str = None,
):
    """Visualize sensor readings.
    
    Args:
        env: Environment with sensors
        save_path: Path to save figure
    """
    obs = env.reset()
    
    # Take a few steps to get sensor readings
    for _ in range(10):
        action = env.action_space.sample()
        obs, _, _, _, _ = env.step(action)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    half = env.field.size / 2
    
    # 1. Field with robot position and LiDAR
    ax1 = axes[0, 0]
    ax1.set_xlim(-half - 5, half + 5)
    ax1.set_ylim(-half - 5, half + 5)
    ax1.set_aspect('equal')
    ax1.set_title('Robot Position & LiDAR')
    
    # Field
    ax1.plot([-half, half, half, -half, -half],
            [-half, -half, half, half, -half],
            'k-', linewidth=2)
    
    # Robot
    ax1.plot(env.state.x, env.state.y, 'ro', markersize=15, label='Robot')
    
    # LiDAR beams
    lidar_reading = env.sensors.lidar.read(
        env.state.x, env.state.y, env.state.heading,
        env.field, env.sensors.timestamp
    )
    if lidar_reading:
        for i in range(0, len(lidar_reading.ranges), 10):  # Sample every 10th beam
            angle = env.state.heading + lidar_reading.angles[i]
            dist = lidar_reading.ranges[i]
            end_x = env.state.x + dist * np.cos(angle)
            end_y = env.state.y + dist * np.sin(angle)
            ax1.plot([env.state.x, end_x], [env.state.y, end_y],
                    'g-', alpha=0.3, linewidth=0.5)
    
    ax1.legend()
    
    # 2. Local coverage map
    ax2 = axes[0, 1]
    local_coverage = env.field.get_local_coverage(
        env.state.x, env.state.y, env.state.heading,
        local_size=20.0, resolution=2.5
    )
    im = ax2.imshow(local_coverage, origin='lower', cmap='YlGn',
                    vmin=0, vmax=1)
    ax2.set_title('Local Coverage Map')
    plt.colorbar(im, ax=ax2)
    
    # 3. Observation vector
    ax3 = axes[1, 0]
    obs_labels = ['x', 'y', 'cos_h', 'sin_h', 'vel', 'steer', 'impl',
                  'gps_x', 'gps_y', 'heading', 'ang_vel'] + \
                 [f'lidar_{i}' for i in range(8)] + \
                 [f'cov_{i}' for i in range(64)]
    
    plot_obs = obs[:min(len(obs), 30)]  # First 30 values
    plot_labels = obs_labels[:len(plot_obs)]
    
    ax3.barh(range(len(plot_obs)), plot_obs)
    ax3.set_yticks(range(len(plot_obs)))
    ax3.set_yticklabels(plot_labels, fontsize=8)
    ax3.set_xlabel('Normalized Value')
    ax3.set_title('Observation Vector (First 30)')
    ax3.grid(True, alpha=0.3)
    
    # 4. Coverage progress
    ax4 = axes[1, 1]
    coverage_grid = env.field.coverage_grid
    im = ax4.imshow(coverage_grid, origin='lower', cmap='YlGn',
                   extent=[-half, half, -half, half],
                   vmin=0, vmax=1)
    ax4.plot(env.state.x, env.state.y, 'ro', markersize=10)
    ax4.set_aspect('equal')
    ax4.set_title(f'Global Coverage: {env.field.get_coverage_percentage():.1f}%')
    plt.colorbar(im, ax=ax4)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize Raven DOT simulation")
    parser.add_argument("--mode", type=str, default="field",
                        choices=["field", "coverage_pattern", "animation", "sensors", "rewards"],
                        help="Visualization mode")
    parser.add_argument("--env", type=str, default="dot_coverage",
                        choices=["dot_coverage", "dot_row_follow", "dot_multi_implement"],
                        help="Environment type")
    parser.add_argument("--field-size", type=float, default=100.0,
                        help="Field size in meters")
    parser.add_argument("--implement-width", type=float, default=12.0,
                        help="Implement width")
    parser.add_argument("--pattern", type=str, default="lawn_mower",
                        choices=["lawn_mower", "spiral"],
                        help="Coverage pattern")
    parser.add_argument("--steps", type=int, default=500,
                        help="Number of steps for animation")
    parser.add_argument("--save", type=str, default=None,
                        help="Path to save output")
    parser.add_argument("--log-file", type=str, default=None,
                        help="Log file for reward curves")
    
    args = parser.parse_args()
    
    if args.mode == "field":
        # Create environment and plot field
        if args.env == "dot_coverage":
            env = DOTCoverageEnv()
        elif args.env == "dot_row_follow":
            env = DOTRowFollowEnv()
        else:
            env = DOTMultiImplementEnv()
        
        env.reset()
        plot_field(env.field, save_path=args.save, title=f"Raven DOT Field - {args.env}")
        env.close()
    
    elif args.mode == "coverage_pattern":
        visualize_coverage_pattern(
            field_size=args.field_size,
            implement_width=args.implement_width,
            pattern=args.pattern,
            save_path=args.save,
        )
    
    elif args.mode == "animation":
        if args.env == "dot_coverage":
            env = DOTCoverageEnv()
        elif args.env == "dot_row_follow":
            env = DOTRowFollowEnv()
        else:
            env = DOTMultiImplementEnv()
        
        save_path = args.save or "raven_dot_animation.gif"
        create_animation(env, num_steps=args.steps, save_path=save_path)
        env.close()
    
    elif args.mode == "sensors":
        if args.env == "dot_coverage":
            env = DOTCoverageEnv()
        elif args.env == "dot_row_follow":
            env = DOTRowFollowEnv()
        else:
            env = DOTMultiImplementEnv()
        
        save_path = args.save or "sensor_visualization.png"
        visualize_sensors(env, save_path=save_path)
        env.close()
    
    elif args.mode == "rewards":
        plot_reward_curves(log_file=args.log_file, save_path=args.save)


if __name__ == "__main__":
    main()
