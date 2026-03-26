"""Configuration management for Raven DOT environment."""

import os
import json
from dataclasses import dataclass, field as dataclass_field
from typing import Dict, List, Tuple, Optional
import numpy as np


@dataclass
class RobotConfig:
    """Raven DOT/OMNiPOWER robot configuration."""
    
    # Physical dimensions (meters)
    length: float = 3.5
    width: float = 2.0
    wheelbase: float = 2.5
    track_width: float = 1.8
    min_turning_radius: float = 5.0
    
    # Dynamic limits
    max_velocity: float = 5.0  # m/s (~18 km/h)
    max_acceleration: float = 2.0  # m/s²
    max_steering_angle: float = 0.52  # radians (~30 degrees)
    max_steering_rate: float = 0.5  # rad/s
    
    # Powertrain
    powertrain_type: str = "hybrid"  # electric, diesel, hybrid
    fuel_capacity: float = 100.0  # liters
    fuel_consumption_rate: float = 10.0  # liters/hour at max power
    
    # Implement specifications
    implement_width: float = 12.0  # meters (typical seeder/sprayer)
    implement_lift_time: float = 2.0  # seconds
    
    @property
    def max_angular_velocity(self) -> float:
        """Maximum angular velocity based on min turning radius."""
        return self.max_velocity / self.min_turning_radius


@dataclass
class FieldConfig:
    """Field environment configuration."""
    
    # Field dimensions (meters)
    size: float = 100.0
    grid_resolution: float = 0.5
    
    # Row crop settings
    row_spacing: float = 0.76  # meters (typical corn spacing)
    row_length: float = 50.0
    num_rows: int = 20
    
    # Field types: "open", "row_crop", "irregular", "with_obstacles"
    field_type: str = "row_crop"
    
    # Boundary padding
    boundary_padding: float = 5.0
    
    @property
    def grid_size(self) -> int:
        """Number of grid cells per dimension."""
        return int(self.size / self.grid_resolution)


@dataclass
class SensorConfig:
    """Sensor simulation configuration."""
    
    # GPS settings
    gps_type: str = "rtk"  # "standard", "rtk"
    gps_noise_std: float = 0.1  # meters
    gps_rtk_accuracy: float = 0.02  # meters
    gps_update_rate: float = 10.0  # Hz
    
    # IMU settings
    imu_noise_std: float = 0.01
    imu_drift_rate: float = 0.001  # rad/s
    imu_update_rate: float = 100.0  # Hz
    
    # LiDAR settings
    lidar_range: float = 50.0  # meters
    lidar_num_beams: int = 360
    lidar_noise_std: float = 0.05  # meters
    lidar_update_rate: float = 10.0  # Hz
    
    # Camera settings
    camera_fov: float = 120.0  # degrees
    camera_resolution: Tuple[int, int] = (640, 480)
    
    @property
    def gps_accuracy(self) -> float:
        """Effective GPS accuracy based on type."""
        if self.gps_type == "rtk":
            return self.gps_rtk_accuracy
        return self.gps_noise_std


@dataclass
class RewardConfig:
    """Reward function configuration."""
    
    # Coverage task rewards
    coverage_reward_scale: float = 1.0
    overlap_penalty_scale: float = 0.5
    new_area_bonus: float = 10.0
    
    # Efficiency penalties
    time_penalty_scale: float = 0.01
    fuel_penalty_scale: float = 0.001
    distance_penalty_scale: float = 0.001
    
    # Safety penalties
    boundary_penalty: float = -10.0
    obstacle_penalty: float = -50.0
    crop_damage_penalty: float = -100.0
    
    # Task completion
    completion_bonus: float = 100.0
    truncation_penalty: float = -10.0
    
    # Row following
    row_deviation_penalty_scale: float = 1.0
    row_alignment_reward_scale: float = 0.5
    
    # Multi-implement
    implement_change_penalty: float = -5.0
    wrong_implement_penalty: float = -20.0


@dataclass
class SimulationConfig:
    """Simulation physics and timing configuration."""
    
    # Time step
    dt: float = 0.05  # 20 Hz simulation
    physics_steps: int = 1
    
    # Episode settings
    max_episode_steps: int = 1000
    
    # Random seed
    seed: Optional[int] = None


@dataclass
class DOTConfig:
    """Complete DOT environment configuration."""
    
    robot: RobotConfig = dataclass_field(default_factory=RobotConfig)
    field: FieldConfig = dataclass_field(default_factory=FieldConfig)
    sensors: SensorConfig = dataclass_field(default_factory=SensorConfig)
    rewards: RewardConfig = dataclass_field(default_factory=RewardConfig)
    simulation: SimulationConfig = dataclass_field(default_factory=SimulationConfig)
    
    # Task type: "coverage", "row_follow", "multi_implement"
    task: str = "coverage"
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> "DOTConfig":
        """Create config from dictionary."""
        return cls(
            robot=RobotConfig(**config_dict.get("robot", {})),
            field=FieldConfig(**config_dict.get("field", {})),
            sensors=SensorConfig(**config_dict.get("sensors", {})),
            rewards=RewardConfig(**config_dict.get("rewards", {})),
            simulation=SimulationConfig(**config_dict.get("simulation", {})),
            task=config_dict.get("task", "coverage"),
        )
    
    @classmethod
    def from_json(cls, json_path: str) -> "DOTConfig":
        """Load config from JSON file."""
        with open(json_path, "r") as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
    
    def to_dict(self) -> Dict:
        """Convert config to dictionary."""
        return {
            "robot": self.robot.__dict__,
            "field": self.field.__dict__,
            "sensors": self.sensors.__dict__,
            "rewards": self.rewards.__dict__,
            "simulation": self.simulation.__dict__,
            "task": self.task,
        }
    
    def to_json(self, json_path: str):
        """Save config to JSON file."""
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


# Preset configurations
DOT_COVERAGE_CONFIG = DOTConfig(
    task="coverage",
    field=FieldConfig(field_type="open", size=100.0),
)

DOT_ROW_FOLLOW_CONFIG = DOTConfig(
    task="row_follow",
    field=FieldConfig(field_type="row_crop", row_spacing=0.76, num_rows=20),
)

DOT_MULTI_IMPLEMENT_CONFIG = DOTConfig(
    task="multi_implement",
    field=FieldConfig(field_type="row_crop", size=200.0, num_rows=40),
    robot=RobotConfig(implement_width=6.0),
)
