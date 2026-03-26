"""Physics and kinematics for Raven DOT agricultural robot."""

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class DOTState:
    """Complete state of the DOT robot."""
    
    x: float = 0.0  # Position (meters)
    y: float = 0.0
    heading: float = 0.0  # Orientation (radians, 0 = East)
    velocity: float = 0.0  # Linear velocity (m/s)
    steering_angle: float = 0.0  # Steering angle (radians)
    implement_height: float = 0.0  # 0 = down/working, 1 = up/transport
    
    # Optional: track width for differential drive calculation
    track_width: float = 1.8  # meters
    wheelbase: float = 2.5  # meters
    
    def copy(self) -> "DOTState":
        """Create a copy of the state."""
        return DOTState(
            x=self.x,
            y=self.y,
            heading=self.heading,
            velocity=self.velocity,
            steering_angle=self.steering_angle,
            implement_height=self.implement_height,
            track_width=self.track_width,
            wheelbase=self.wheelbase,
        )
    
    @property
    def position(self) -> np.ndarray:
        """Get position as numpy array."""
        return np.array([self.x, self.y])
    
    @property
    def pose(self) -> np.ndarray:
        """Get full pose [x, y, heading]."""
        return np.array([self.x, self.y, self.heading])
    
    def to_array(self) -> np.ndarray:
        """Convert state to numpy array."""
        return np.array([
            self.x, self.y, self.heading,
            self.velocity, self.steering_angle, self.implement_height
        ])
    
    @classmethod
    def from_array(cls, arr: np.ndarray) -> "DOTState":
        """Create state from numpy array."""
        return cls(
            x=arr[0], y=arr[1], heading=arr[2],
            velocity=arr[3], steering_angle=arr[4], implement_height=arr[5]
        )


class DOTKinematics:
    """Kinematic model for Raven DOT (Ackermann steering)."""
    
    def __init__(
        self,
        wheelbase: float = 2.5,
        track_width: float = 1.8,
        min_turning_radius: float = 5.0,
        max_velocity: float = 5.0,
        max_steering_angle: float = 0.52,
        max_acceleration: float = 2.0,
        max_steering_rate: float = 0.5,
    ):
        self.wheelbase = wheelbase
        self.track_width = track_width
        self.min_turning_radius = min_turning_radius
        self.max_velocity = max_velocity
        self.max_steering_angle = max_steering_angle
        self.max_acceleration = max_acceleration
        self.max_steering_rate = max_steering_rate
    
    def clip_action(self, action: np.ndarray) -> np.ndarray:
        """Clip action to valid range."""
        # Action: [steering_angle, throttle, implement_lift]
        clipped = np.clip(action, -1.0, 1.0)
        return clipped
    
    def action_to_commands(
        self, action: np.ndarray, current_steering: float, dt: float
    ) -> Tuple[float, float, float]:
        """Convert normalized action to robot commands.
        
        Args:
            action: Normalized action [-1, 1] for [steering, throttle, implement]
            current_steering: Current steering angle
            dt: Time step
            
        Returns:
            Tuple of (target_steering, target_velocity, implement_height)
        """
        # Denormalize steering (rate-limited)
        steering_rate = action[0] * self.max_steering_rate
        target_steering = current_steering + steering_rate * dt
        target_steering = np.clip(target_steering, -self.max_steering_angle, self.max_steering_angle)
        
        # Denormalize throttle (target velocity)
        target_velocity = action[1] * self.max_velocity
        
        # Implement height (0 = down, 1 = up)
        implement_height = (action[2] + 1.0) / 2.0  # Map [-1, 1] to [0, 1]
        
        return target_steering, target_velocity, implement_height
    
    def update_state(
        self, state: DOTState, action: np.ndarray, dt: float
    ) -> DOTState:
        """Update robot state using Ackermann steering kinematics.
        
        Args:
            state: Current robot state
            action: Normalized action [-1, 1] for [steering, throttle, implement]
            dt: Time step
            
        Returns:
            Updated robot state
        """
        # Get commands from action
        target_steering, target_velocity, implement_height = self.action_to_commands(
            action, state.steering_angle, dt
        )
        
        # Update velocity with acceleration limit
        velocity_diff = target_velocity - state.velocity
        velocity_diff = np.clip(
            velocity_diff, -self.max_acceleration * dt, self.max_acceleration * dt
        )
        new_velocity = state.velocity + velocity_diff
        
        # Ackermann steering kinematics
        if abs(target_steering) < 1e-6:
            # Straight line motion
            dx = new_velocity * np.cos(state.heading) * dt
            dy = new_velocity * np.sin(state.heading) * dt
            d_heading = 0.0
        else:
            # Curved motion (bicycle model)
            turning_radius = self.wheelbase / np.tan(target_steering)
            d_heading = new_velocity / turning_radius * dt
            
            # Update position
            if abs(d_heading) < 1e-6:
                dx = new_velocity * np.cos(state.heading) * dt
                dy = new_velocity * np.sin(state.heading) * dt
            else:
                dx = turning_radius * (
                    np.sin(state.heading + d_heading) - np.sin(state.heading)
                )
                dy = turning_radius * (
                    np.cos(state.heading) - np.cos(state.heading + d_heading)
                )
        
        # Create new state
        new_state = DOTState(
            x=state.x + dx,
            y=state.y + dy,
            heading=(state.heading + d_heading) % (2 * np.pi),
            velocity=new_velocity,
            steering_angle=target_steering,
            implement_height=implement_height,
            track_width=self.track_width,
            wheelbase=self.wheelbase,
        )
        
        return new_state
    
    def get_implement_corners(
        self, state: DOTState, implement_width: float
    ) -> np.ndarray:
        """Get the four corners of the implement coverage area.
        
        Args:
            state: Current robot state
            implement_width: Width of the implement
            
        Returns:
            Array of shape (4, 2) with corner coordinates
        """
        if state.implement_height > 0.1:
            # Implement is raised - no coverage
            return np.zeros((4, 2))
        
        # Calculate implement position (behind robot)
        cos_h = np.cos(state.heading)
        sin_h = np.sin(state.heading)
        
        # Implement is centered behind the robot
        implement_center_x = state.x - self.wheelbase * 0.3 * cos_h
        implement_center_y = state.y - self.wheelbase * 0.3 * sin_h
        
        # Half width perpendicular to heading
        half_width = implement_width / 2
        perp_x = -sin_h * half_width
        perp_y = cos_h * half_width
        
        # Four corners of implement coverage
        # Simple rectangle aligned with robot heading
        corners = np.array([
            [implement_center_x + perp_x, implement_center_y + perp_y],
            [implement_center_x - perp_x, implement_center_y - perp_y],
            [implement_center_x - perp_x - cos_h, implement_center_y - perp_y - sin_h],
            [implement_center_x + perp_x - cos_h, implement_center_y + perp_y - sin_h],
        ])
        
        return corners


class DifferentialDriveKinematics(DOTKinematics):
    """Alternative differential drive kinematics model."""
    
    def update_state(
        self, state: DOTState, action: np.ndarray, dt: float
    ) -> DOTState:
        """Update state using differential drive kinematics.
        
        Action: [angular_velocity, linear_velocity, implement]
        """
        # Denormalize action
        angular_vel = action[0] * self.max_velocity / self.min_turning_radius
        target_velocity = action[1] * self.max_velocity
        implement_height = (action[2] + 1.0) / 2.0
        
        # Velocity update with acceleration limit
        velocity_diff = target_velocity - state.velocity
        velocity_diff = np.clip(
            velocity_diff, -self.max_acceleration * dt, self.max_acceleration * dt
        )
        new_velocity = state.velocity + velocity_diff
        
        # Differential drive kinematics
        d_heading = angular_vel * dt
        
        if abs(angular_vel) < 1e-6:
            # Straight line
            dx = new_velocity * np.cos(state.heading) * dt
            dy = new_velocity * np.sin(state.heading) * dt
        else:
            # Arc motion
            radius = new_velocity / angular_vel
            dx = radius * (np.sin(state.heading + d_heading) - np.sin(state.heading))
            dy = radius * (np.cos(state.heading) - np.cos(state.heading + d_heading))
        
        # Calculate equivalent steering angle for compatibility
        if abs(new_velocity) > 0.01:
            steering_angle = np.arctan(angular_vel * self.wheelbase / new_velocity)
            steering_angle = np.clip(steering_angle, -self.max_steering_angle, self.max_steering_angle)
        else:
            steering_angle = 0.0
        
        return DOTState(
            x=state.x + dx,
            y=state.y + dy,
            heading=(state.heading + d_heading) % (2 * np.pi),
            velocity=new_velocity,
            steering_angle=steering_angle,
            implement_height=implement_height,
            track_width=self.track_width,
            wheelbase=self.wheelbase,
        )
