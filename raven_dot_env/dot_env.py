"""PufferLib environment for Raven DOT agricultural robot."""

import numpy as np
from typing import Optional, Tuple, Dict, List

# Optional gymnasium import
try:
    import gymnasium
    HAS_GYMNASIUM = True
except ImportError:
    HAS_GYMNASIUM = False
    # Create dummy spaces
    class DummySpace:
        def __init__(self, shape):
            self.shape = shape
    
    class DummyBox(DummySpace):
        def __init__(self, low, high, shape, dtype):
            super().__init__(shape)
            self.low = np.array(low)
            self.high = np.array(high)
            self.dtype = dtype
        
        def sample(self):
            return np.random.uniform(-1, 1, size=self.shape).astype(self.dtype)
    
    class DummySpacesModule:
        """Dummy gymnasium.spaces module"""
        Box = DummyBox
    
    class DummyGymnasium:
        """Dummy gymnasium module"""
        spaces = DummySpacesModule()
    
    gymnasium = DummyGymnasium()

# Import pufferlib - handle both newer and older versions
try:
    import pufferlib
    from pufferlib.environment import PufferEnv
except ImportError:
    # Fallback for older pufferlib versions
    PufferEnv = object

from raven_dot_env.config import DOTConfig, DOT_COVERAGE_CONFIG, DOT_ROW_FOLLOW_CONFIG, DOT_MULTI_IMPLEMENT_CONFIG
from raven_dot_env.physics import DOTState, DOTKinematics
from raven_dot_env.field import Field, CoveragePathPlanner
from raven_dot_env.sensors import SensorSuite
from raven_dot_env.navigation import compute_distance_to_nearest_obstacle


class BaseDOTEnv:
    """Base class for Raven DOT RL environments."""
    
    def __init__(
        self,
        config: Optional[DOTConfig] = None,
        num_envs: int = 1,
        render_mode: Optional[str] = None,
    ):
        self.config = config or DOT_COVERAGE_CONFIG
        self.num_envs = num_envs
        self.render_mode = render_mode
        
        # Initialize physics
        self.kinematics = DOTKinematics(
            wheelbase=self.config.robot.wheelbase,
            track_width=self.config.robot.track_width,
            min_turning_radius=self.config.robot.min_turning_radius,
            max_velocity=self.config.robot.max_velocity,
            max_steering_angle=self.config.robot.max_steering_angle,
            max_acceleration=self.config.robot.max_acceleration,
            max_steering_rate=self.config.robot.max_steering_rate,
        )
        
        # Initialize field
        self.field = Field(
            size=self.config.field.size,
            resolution=self.config.field.grid_resolution,
            field_type=self.config.field.field_type,
            boundary_padding=self.config.field.boundary_padding,
        )
        
        # Initialize sensors
        self.sensors = SensorSuite(
            gps_config={
                "noise_std": self.config.sensors.gps_noise_std,
                "rtk_accuracy": self.config.sensors.gps_rtk_accuracy,
                "use_rtk": self.config.sensors.gps_type == "rtk",
                "update_rate": self.config.sensors.gps_update_rate,
            },
            imu_config={
                "noise_std": self.config.sensors.imu_noise_std,
                "drift_rate": self.config.sensors.imu_drift_rate,
                "update_rate": self.config.sensors.imu_update_rate,
            },
            lidar_config={
                "range_max": self.config.sensors.lidar_range,
                "num_beams": self.config.sensors.lidar_num_beams,
                "noise_std": self.config.sensors.lidar_noise_std,
                "update_rate": self.config.sensors.lidar_update_rate,
            },
        )
        
        # Episode tracking
        self.state: Optional[DOTState] = None
        self.steps = 0
        self.episode_reward = 0.0
        self.path_history: List[Tuple[float, float]] = []
        
        # Action and observation spaces
        self.action_space = gymnasium.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),  # [steering, throttle, implement]
            dtype=np.float32,
        )
        
        # Observation: [x, y, heading, velocity, steering, implement, 
        #               gps_x, gps_y, gps_heading, 
        #               lidar_bins(8), coverage_local(64)]
        obs_dim = 9 + 8 + 64  # Basic state + lidar + local coverage
        self.observation_space = gymnasium.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )
        
        # Seed
        self._seed = self.config.simulation.seed or np.random.randint(0, 2**31)
        self.rng = np.random.RandomState(self._seed)
        
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset environment to initial state."""
        if seed is not None:
            self._seed = seed
            self.rng = np.random.RandomState(seed)
        
        # Reset state
        self.state = self._get_initial_state()
        self.steps = 0
        self.episode_reward = 0.0
        self.path_history = [(self.state.x, self.state.y)]
        
        # Reset field coverage
        self.field.reset()
        
        # Reset sensors
        self.sensors.reset()
        
        return self._get_observation()
    
    def _get_initial_state(self) -> DOTState:
        """Get initial robot state."""
        # Start at a corner of the field
        half = self.field.size / 2 - self.field.boundary_padding - 2.0
        
        # Randomize start position slightly
        start_x = -half + self.rng.uniform(-1, 1)
        start_y = -half + self.rng.uniform(-1, 1)
        start_heading = self.rng.uniform(0, 2 * np.pi)
        
        return DOTState(
            x=start_x,
            y=start_y,
            heading=start_heading,
            velocity=0.0,
            steering_angle=0.0,
            implement_height=1.0,  # Start with implement raised
            track_width=self.config.robot.track_width,
            wheelbase=self.config.robot.wheelbase,
        )
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one environment step.
        
        Args:
            action: Normalized action [steering, throttle, implement]
            
        Returns:
            Tuple of (observation, reward, terminated, truncated, info)
        """
        if self.state is None:
            raise RuntimeError("Environment not reset. Call reset() first.")
        
        # Clip action
        action = np.clip(action, -1.0, 1.0)
        
        # Update physics
        dt = self.config.simulation.dt
        prev_state = self.state.copy()
        self.state = self.kinematics.update_state(self.state, action, dt)
        
        # Mark path history
        self.path_history.append((self.state.x, self.state.y))
        if len(self.path_history) > 1000:
            self.path_history = self.path_history[-1000:]
        
        # Update sensors
        angular_vel = (self.state.heading - prev_state.heading) / dt
        linear_acc = (self.state.velocity - prev_state.velocity) / dt
        sensor_readings = self.sensors.update(
            self.state.x, self.state.y,
            self.state.heading,
            angular_vel, linear_acc,
            self.field, dt
        )
        
        # Compute reward
        reward, info = self._compute_reward(action, prev_state, sensor_readings)
        self.episode_reward += reward
        
        # Check termination
        terminated = self._check_termination()
        truncated = self.steps >= self.config.simulation.max_episode_steps
        
        if truncated:
            reward += self.config.rewards.truncation_penalty
        
        self.steps += 1
        
        # Add info
        info.update({
            "steps": self.steps,
            "episode_reward": self.episode_reward,
            "coverage_percent": self.field.get_coverage_percentage(),
            "position": (self.state.x, self.state.y),
        })
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        if self.state is None:
            return np.zeros(self.observation_space.shape[0], dtype=np.float32)
        
        obs = []
        
        # Robot state
        obs.extend([
            self.state.x / self.field.size,  # Normalize
            self.state.y / self.field.size,
            np.cos(self.state.heading),
            np.sin(self.state.heading),
            self.state.velocity / self.config.robot.max_velocity,
            self.state.steering_angle / self.config.robot.max_steering_angle,
            self.state.implement_height,
        ])
        
        # Sensor readings (use true values as fallback)
        gps_reading = self.sensors.gps.read(
            self.state.x, self.state.y, self.sensors.timestamp
        )
        if gps_reading:
            obs.extend([
                gps_reading.x / self.field.size,
                gps_reading.y / self.field.size,
            ])
        else:
            obs.extend([self.state.x / self.field.size, self.state.y / self.field.size])
        
        # LiDAR obstacle distances
        lidar_reading = self.sensors.lidar.read(
            self.state.x, self.state.y, self.state.heading,
            self.field, self.sensors.timestamp
        )
        if lidar_reading:
            distances = self.sensors.lidar.get_obstacle_distances(lidar_reading, 8)
            obs.extend(distances / self.config.sensors.lidar_range)
        else:
            obs.extend([1.0] * 8)  # No obstacles detected
        
        # Local coverage map
        local_coverage = self.field.get_local_coverage(
            self.state.x, self.state.y, self.state.heading,
            local_size=20.0, resolution=2.5
        )
        obs.extend(local_coverage.flatten())
        
        return np.array(obs, dtype=np.float32)
    
    def _compute_reward(
        self,
        action: np.ndarray,
        prev_state: DOTState,
        sensor_readings: dict,
    ) -> Tuple[float, dict]:
        """Compute reward for current step. Subclasses override this."""
        raise NotImplementedError
    
    def _check_termination(self) -> bool:
        """Check if episode should terminate."""
        # Terminate if out of bounds
        if not self.field.is_valid_position(self.state.x, self.state.y):
            return True
        
        # Terminate if collision with obstacle
        if self.field.is_in_obstacle(self.state.x, self.state.y):
            return True
        
        return False
    
    def render(self):
        """Render environment (placeholder for subclasses)."""
        pass
    
    def close(self):
        """Close environment."""
        pass


class DOTCoverageEnv(BaseDOTEnv):
    """Field coverage task: cover as much area as possible."""
    
    def __init__(self, **kwargs):
        config = kwargs.pop("config", None) or DOT_COVERAGE_CONFIG
        config.task = "coverage"
        super().__init__(config=config, **kwargs)
    
    def _compute_reward(
        self,
        action: np.ndarray,
        prev_state: DOTState,
        sensor_readings: dict,
    ) -> Tuple[float, dict]:
        """Compute coverage reward."""
        info = {}
        reward = 0.0
        
        # Mark coverage if implement is down
        if self.state.implement_height < 0.5:
            new_coverage = self.field.mark_coverage(
                self.state.x, self.state.y,
                self.config.robot.implement_width,
                new_only=True
            )
            
            # Reward for new coverage
            coverage_reward = new_coverage * self.config.rewards.coverage_reward_scale
            reward += coverage_reward
            
            # Bonus for new area
            if new_coverage > 0:
                reward += self.config.rewards.new_area_bonus
            
            info["new_coverage"] = new_coverage
        
        # Time penalty
        reward -= self.config.rewards.time_penalty_scale
        
        # Distance penalty (fuel)
        dist = np.sqrt(
            (self.state.x - prev_state.x)**2 +
            (self.state.y - prev_state.y)**2
        )
        reward -= dist * self.config.rewards.distance_penalty_scale
        
        # Boundary penalty (soft)
        if not self.field.is_inside_boundary(self.state.x, self.state.y):
            reward += self.config.rewards.boundary_penalty
        
        # Obstacle penalty
        if self.field.is_in_obstacle(self.state.x, self.state.y):
            reward += self.config.rewards.obstacle_penalty
        
        # Completion bonus
        if self.field.get_coverage_fraction() >= 0.95:
            reward += self.config.rewards.completion_bonus
            info["coverage_complete"] = True
        
        return reward, info


class DOTRowFollowEnv(BaseDOTEnv):
    """Row following task: follow crop rows precisely."""
    
    def __init__(self, **kwargs):
        config = kwargs.pop("config", None) or DOT_ROW_FOLLOW_CONFIG
        config.task = "row_follow"
        super().__init__(config=config, **kwargs)
        
        # Track which row we're on
        self.current_row = 0
        self.rows_completed = 0
        self.current_row_progress = 0.0
    
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset environment."""
        obs = super().reset(seed)
        self.current_row = 0
        self.rows_completed = 0
        self.current_row_progress = 0.0
        return obs
    
    def _get_initial_state(self) -> DOTState:
        """Start at beginning of first row."""
        half = self.field.size / 2 - self.field.boundary_padding
        
        # Start at first row
        start_x = -half
        start_y = -half + self.config.robot.implement_width / 2
        
        return DOTState(
            x=start_x,
            y=start_y,
            heading=0.0,  # Facing along row
            velocity=0.0,
            steering_angle=0.0,
            implement_height=0.0,  # Implement down for row following
            track_width=self.config.robot.track_width,
            wheelbase=self.config.robot.wheelbase,
        )
    
    def _compute_reward(
        self,
        action: np.ndarray,
        prev_state: DOTState,
        sensor_readings: dict,
    ) -> Tuple[float, dict]:
        """Compute row following reward."""
        info = {}
        reward = 0.0
        
        # Calculate row position
        row_spacing = self.config.field.row_spacing
        target_y = -self.field.size/2 + self.field.boundary_padding + \
                   self.current_row * row_spacing + row_spacing / 2
        
        # Cross-track error
        cross_track_error = abs(self.state.y - target_y)
        
        # Heading error (should be along row, i.e., heading = 0 or pi)
        heading_error = abs(np.sin(self.state.heading))  # 0 when aligned with x-axis
        
        # Reward for staying on row
        row_alignment_reward = (
            self.config.rewards.row_alignment_reward_scale *
            (1.0 - min(cross_track_error / row_spacing, 1.0))
        )
        reward += row_alignment_reward
        
        # Penalty for deviation
        deviation_penalty = (
            self.config.rewards.row_deviation_penalty_scale * cross_track_error
        )
        reward -= deviation_penalty
        
        # Penalty for crop damage (implement down but off row)
        if self.state.implement_height < 0.5 and cross_track_error > row_spacing / 2:
            reward += self.config.rewards.crop_damage_penalty
            info["crop_damage"] = True
        
        # Progress along row
        half = self.field.size / 2 - self.field.boundary_padding
        row_length = self.field.size - 2 * self.field.boundary_padding
        
        if self.state.x > half and prev_state.x <= half:
            # Completed a row
            self.rows_completed += 1
            self.current_row += 1
            reward += self.config.rewards.completion_bonus
            info["row_completed"] = True
        
        # Time penalty
        reward -= self.config.rewards.time_penalty_scale
        
        info["cross_track_error"] = cross_track_error
        info["heading_error"] = heading_error
        
        return reward, info


class DOTMultiImplementEnv(BaseDOTEnv):
    """Multi-implement mission: sequential operations."""
    
    def __init__(self, **kwargs):
        config = kwargs.pop("config", None) or DOT_MULTI_IMPLEMENT_CONFIG
        config.task = "multi_implement"
        super().__init__(config=config, **kwargs)
        
        # Mission phases: till, seed, spray
        self.phases = ["till", "seed", "spray"]
        self.current_phase = 0
        self.phase_coverage = [0.0, 0.0, 0.0]
    
    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        """Reset environment."""
        obs = super().reset(seed)
        self.current_phase = 0
        self.phase_coverage = [0.0, 0.0, 0.0]
        return obs
    
    def _compute_reward(
        self,
        action: np.ndarray,
        prev_state: DOTState,
        sensor_readings: dict,
    ) -> Tuple[float, dict]:
        """Compute multi-implement mission reward."""
        info = {"phase": self.phases[self.current_phase]}
        reward = 0.0
        
        phase = self.phases[self.current_phase]
        
        # Each phase requires implement down and coverage
        if self.state.implement_height < 0.5:
            # Mark coverage for this phase
            prev_coverage = self.phase_coverage[self.current_phase]
            
            new_coverage = self.field.mark_coverage(
                self.state.x, self.state.y,
                self.config.robot.implement_width,
                new_only=True
            )
            
            self.phase_coverage[self.current_phase] += new_coverage
            
            # Reward for new coverage
            coverage_reward = new_coverage * self.config.rewards.coverage_reward_scale
            reward += coverage_reward
            
            # Bonus for progressing phase
            if prev_coverage < self.field.total_area * 0.9 and \
               self.phase_coverage[self.current_phase] >= self.field.total_area * 0.9:
                reward += self.config.rewards.completion_bonus
                info["phase_complete"] = phase
                
                # Advance to next phase
                self.current_phase = min(self.current_phase + 1, len(self.phases) - 1)
                # Reset coverage grid for next phase
                self.field.reset()
        
        # Penalty for wrong implement state
        if phase == "transport" and self.state.implement_height < 0.5:
            reward += self.config.rewards.wrong_implement_penalty
        
        # Time penalty
        reward -= self.config.rewards.time_penalty_scale
        
        # Fuel penalty
        dist = np.sqrt(
            (self.state.x - prev_state.x)**2 +
            (self.state.y - prev_state.y)**2
        )
        reward -= dist * self.config.rewards.fuel_penalty_scale
        
        # Mission complete bonus
        if self.current_phase >= len(self.phases) - 1 and \
           self.phase_coverage[-1] >= self.field.total_area * 0.9:
            reward += self.config.rewards.completion_bonus * 10  # Big bonus
            info["mission_complete"] = True
        
        info["phase_coverage"] = self.phase_coverage[self.current_phase]
        return reward, info


# PufferLib registration support
try:
    import pufferlib
    
    class PufferDOTCoverageEnv(BaseDOTEnv, PufferEnv):
        """PufferLib-compatible coverage environment."""
        
        def __init__(self, config=None):
            if config is None:
                config = DOT_COVERAGE_CONFIG
            super().__init__(config=config)
        
        def _compute_reward(self, action, prev_state, sensor_readings):
            """Coverage reward implementation."""
            info = {}
            reward = 0.0
            
            if self.state.implement_height < 0.5:
                new_coverage = self.field.mark_coverage(
                    self.state.x, self.state.y,
                    self.config.robot.implement_width,
                    new_only=True
                )
                reward += new_coverage * self.config.rewards.coverage_reward_scale
                if new_coverage > 0:
                    reward += self.config.rewards.new_area_bonus
                info["new_coverage"] = new_coverage
            
            reward -= self.config.rewards.time_penalty_scale
            
            dist = np.sqrt(
                (self.state.x - prev_state.x)**2 +
                (self.state.y - prev_state.y)**2
            )
            reward -= dist * self.config.rewards.distance_penalty_scale
            
            if not self.field.is_inside_boundary(self.state.x, self.state.y):
                reward += self.config.rewards.boundary_penalty
            
            if self.field.is_in_obstacle(self.state.x, self.state.y):
                reward += self.config.rewards.obstacle_penalty
            
            if self.field.get_coverage_fraction() >= 0.95:
                reward += self.config.rewards.completion_bonus
            
            return reward, info
    
    # Register with PufferLib
    def make_env(config=None):
        return PufferDOTCoverageEnv(config)
    
except ImportError:
    # PufferLib not available, define fallback
    def make_env(config=None):
        return DOTCoverageEnv(config=config)
