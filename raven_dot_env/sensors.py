"""Sensor simulation for Raven DOT robot."""

import numpy as np
from typing import Tuple, Optional, List
from dataclasses import dataclass

# Optional shapely import
try:
    from shapely.geometry import Point
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False


@dataclass
class GPSReading:
    """GPS sensor reading with noise."""
    x: float
    y: float
    accuracy: float
    timestamp: float
    is_rtk: bool = False


@dataclass
class IMUReading:
    """IMU sensor reading with noise and drift."""
    heading: float
    angular_velocity: float
    linear_acceleration: float
    timestamp: float


@dataclass
class LiDARReading:
    """LiDAR sensor reading."""
    ranges: np.ndarray  # Distance to obstacles at each angle
    angles: np.ndarray  # Beam angles
    max_range: float
    timestamp: float


class GPSSensor:
    """GPS sensor with configurable accuracy."""
    
    def __init__(
        self,
        noise_std: float = 0.1,
        rtk_accuracy: float = 0.02,
        use_rtk: bool = True,
        update_rate: float = 10.0,
    ):
        self.noise_std = noise_std
        self.rtk_accuracy = rtk_accuracy
        self.use_rtk = use_rtk
        self.update_rate = update_rate
        self.dt = 1.0 / update_rate
        
        self.last_update = -1.0
    
    def read(
        self,
        true_x: float,
        true_y: float,
        timestamp: float,
    ) -> Optional[GPSReading]:
        """Get GPS reading with simulated noise.
        
        Args:
            true_x: True x position
            true_y: True y position
            timestamp: Current simulation time
            
        Returns:
            GPSReading or None if not time for update
        """
        # Check update rate
        if timestamp - self.last_update < self.dt:
            return None
        
        self.last_update = timestamp
        
        # Add noise based on GPS type
        accuracy = self.rtk_accuracy if self.use_rtk else self.noise_std
        
        noisy_x = true_x + np.random.normal(0, accuracy)
        noisy_y = true_y + np.random.normal(0, accuracy)
        
        return GPSReading(
            x=noisy_x,
            y=noisy_y,
            accuracy=accuracy,
            timestamp=timestamp,
            is_rtk=self.use_rtk,
        )
    
    def reset(self):
        """Reset sensor state."""
        self.last_update = -1.0


class IMUSensor:
    """IMU sensor with drift and noise simulation."""
    
    def __init__(
        self,
        noise_std: float = 0.01,
        drift_rate: float = 0.001,
        update_rate: float = 100.0,
    ):
        self.noise_std = noise_std
        self.drift_rate = drift_rate
        self.update_rate = update_rate
        self.dt = 1.0 / update_rate
        
        self.heading_drift = 0.0
        self.last_update = -1.0
        self.last_heading = 0.0
    
    def read(
        self,
        true_heading: float,
        true_angular_vel: float,
        true_linear_acc: float,
        timestamp: float,
    ) -> Optional[IMUReading]:
        """Get IMU reading with drift and noise.
        
        Args:
            true_heading: True heading angle
            true_angular_vel: True angular velocity
            true_linear_acc: True linear acceleration
            timestamp: Current simulation time
            
        Returns:
            IMUReading or None if not time for update
        """
        if timestamp - self.last_update < self.dt:
            return None
        
        self.last_update = timestamp
        
        # Update drift
        self.heading_drift += np.random.normal(0, self.drift_rate * self.dt)
        
        # Add noise and drift to measurements
        noisy_heading = (true_heading + self.heading_drift + 
                        np.random.normal(0, self.noise_std)) % (2 * np.pi)
        
        noisy_angular_vel = true_angular_vel + np.random.normal(0, self.noise_std)
        noisy_linear_acc = true_linear_acc + np.random.normal(0, self.noise_std)
        
        return IMUReading(
            heading=noisy_heading,
            angular_velocity=noisy_angular_vel,
            linear_acceleration=noisy_linear_acc,
            timestamp=timestamp,
        )
    
    def reset(self):
        """Reset sensor state."""
        self.heading_drift = 0.0
        self.last_update = -1.0
        self.last_heading = 0.0


class LiDARSensor:
    """2D LiDAR sensor for obstacle detection."""
    
    def __init__(
        self,
        range_max: float = 50.0,
        num_beams: int = 360,
        noise_std: float = 0.05,
        update_rate: float = 10.0,
        field_of_view: float = 2 * np.pi,
    ):
        self.range_max = range_max
        self.num_beams = num_beams
        self.noise_std = noise_std
        self.update_rate = update_rate
        self.dt = 1.0 / update_rate
        self.field_of_view = field_of_view
        
        self.last_update = -1.0
        self.angles = np.linspace(-field_of_view/2, field_of_view/2, num_beams)
    
    def read(
        self,
        x: float,
        y: float,
        heading: float,
        field,
        timestamp: float,
    ) -> Optional[LiDARReading]:
        """Get LiDAR reading with obstacle detection.
        
        Args:
            x, y: Robot position
            heading: Robot heading
            field: Field object with obstacles
            timestamp: Current simulation time
            
        Returns:
            LiDARReading or None if not time for update
        """
        if timestamp - self.last_update < self.dt:
            return None
        
        self.last_update = timestamp
        
        ranges = np.full(self.num_beams, self.range_max)
        
        # Check each beam
        for i, angle_offset in enumerate(self.angles):
            beam_angle = heading + angle_offset
            
            # Ray direction
            dx = np.cos(beam_angle)
            dy = np.sin(beam_angle)
            
            # Check intersection with obstacles
            min_range = self.range_max
            
            for obs in field.obstacles:
                # Simple ray-circle intersection for circular obstacles
                if hasattr(obs, 'centroid'):
                    # Shapely object
                    cx, cy = obs.centroid.x, obs.centroid.y
                    radius = np.sqrt(obs.area / np.pi)
                else:
                    # Dict object
                    cx, cy, radius = obs['x'], obs['y'], obs['r']
                
                # Solve quadratic for intersection
                fx = x - cx
                fy = y - cy
                
                a = dx**2 + dy**2
                b = 2 * (fx * dx + fy * dy)
                c = fx**2 + fy**2 - radius**2
                
                discriminant = b**2 - 4 * a * c
                
                if discriminant >= 0:
                    sqrt_disc = np.sqrt(discriminant)
                    t1 = (-b - sqrt_disc) / (2 * a)
                    t2 = (-b + sqrt_disc) / (2 * a)
                    
                    # Find closest positive intersection
                    for t in [t1, t2]:
                        if 0 < t < min_range:
                            min_range = t
            
            # Check boundary
            # Ray-box intersection for field boundary
            half = field.size / 2
            
            # Check all four boundaries
            if abs(dx) > 1e-6:
                tx1 = (-half - x) / dx
                tx2 = (half - x) / dx
                for t in [tx1, tx2]:
                    if 0 < t < min_range:
                        y_int = y + t * dy
                        if -half <= y_int <= half:
                            min_range = t
            
            if abs(dy) > 1e-6:
                ty1 = (-half - y) / dy
                ty2 = (half - y) / dy
                for t in [ty1, ty2]:
                    if 0 < t < min_range:
                        x_int = x + t * dx
                        if -half <= x_int <= half:
                            min_range = t
            
            # Add noise
            if min_range < self.range_max:
                min_range += np.random.normal(0, self.noise_std)
                min_range = max(0.1, min_range)  # Minimum range
            
            ranges[i] = min_range
        
        return LiDARReading(
            ranges=ranges,
            angles=self.angles.copy(),
            max_range=self.range_max,
            timestamp=timestamp,
        )
    
    def get_obstacle_distances(
        self, reading: LiDARReading, angle_bins: int = 8
    ) -> np.ndarray:
        """Get minimum obstacle distances in angle bins.
        
        Args:
            reading: LiDARReading
            angle_bins: Number of bins (e.g., 8 for 45-degree sectors)
            
        Returns:
            Array of minimum distances per bin
        """
        bin_size = len(reading.ranges) // angle_bins
        distances = []
        
        for i in range(angle_bins):
            start = i * bin_size
            end = (i + 1) * bin_size if i < angle_bins - 1 else len(reading.ranges)
            bin_ranges = reading.ranges[start:end]
            # Minimum distance in this sector
            min_dist = np.min(bin_ranges)
            distances.append(min_dist)
        
        return np.array(distances)
    
    def reset(self):
        """Reset sensor state."""
        self.last_update = -1.0


class SensorSuite:
    """Collection of all sensors on the DOT robot."""
    
    def __init__(
        self,
        gps_config: Optional[dict] = None,
        imu_config: Optional[dict] = None,
        lidar_config: Optional[dict] = None,
    ):
        # Default configs
        gps_cfg = gps_config or {}
        imu_cfg = imu_config or {}
        lidar_cfg = lidar_config or {}
        
        self.gps = GPSSensor(**gps_cfg)
        self.imu = IMUSensor(**imu_cfg)
        self.lidar = LiDARSensor(**lidar_cfg)
        
        self.timestamp = 0.0
    
    def update(
        self,
        x: float,
        y: float,
        heading: float,
        angular_vel: float,
        linear_acc: float,
        field,
        dt: float,
    ) -> dict:
        """Update all sensors and return readings.
        
        Args:
            x, y: True position
            heading: True heading
            angular_vel: True angular velocity
            linear_acc: True linear acceleration
            field: Field object
            dt: Time step
            
        Returns:
            Dictionary of sensor readings
        """
        self.timestamp += dt
        
        readings = {
            "gps": self.gps.read(x, y, self.timestamp),
            "imu": self.imu.read(heading, angular_vel, linear_acc, self.timestamp),
            "lidar": self.lidar.read(x, y, heading, field, self.timestamp),
        }
        
        return readings
    
    def get_observation_vector(
        self, readings: dict, include_lidar: bool = True, lidar_bins: int = 8
    ) -> np.ndarray:
        """Convert sensor readings to observation vector.
        
        Args:
            readings: Dictionary from update()
            include_lidar: Whether to include LiDAR data
            lidar_bins: Number of LiDAR angle bins
            
        Returns:
            Observation vector
        """
        obs = []
        
        # GPS position (use true if no reading)
        if readings["gps"]:
            obs.extend([readings["gps"].x, readings["gps"].y])
        else:
            obs.extend([0.0, 0.0])  # Will be filled by caller
        
        # IMU heading
        if readings["imu"]:
            obs.extend([
                readings["imu"].heading,
                readings["imu"].angular_velocity,
            ])
        else:
            obs.extend([0.0, 0.0])
        
        # LiDAR obstacle distances
        if include_lidar and readings["lidar"]:
            distances = self.lidar.get_obstacle_distances(readings["lidar"], lidar_bins)
            obs.extend(distances)
        
        return np.array(obs, dtype=np.float32)
    
    def reset(self):
        """Reset all sensors."""
        self.gps.reset()
        self.imu.reset()
        self.lidar.reset()
        self.timestamp = 0.0
