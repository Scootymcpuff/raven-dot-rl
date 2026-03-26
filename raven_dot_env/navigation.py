"""Navigation utilities for Raven DOT field operations."""

import numpy as np
from typing import List, Tuple, Optional

# Optional shapely import
try:
    from shapely.geometry import Point, LineString
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False


class PurePursuit:
    """Pure pursuit path following controller."""
    
    def __init__(self, lookahead_distance: float = 5.0):
        self.lookahead_distance = lookahead_distance
    
    def find_target_point(
        self,
        x: float,
        y: float,
        path: List[Tuple[float, float]],
    ) -> Optional[Tuple[float, float]]:
        """Find target point on path at lookahead distance.
        
        Args:
            x, y: Current position
            path: List of waypoints
            
        Returns:
            Target point (x, y) or None
        """
        if len(path) < 2:
            return None
        
        # Find closest point on path segments
        closest_dist = float('inf')
        closest_point = None
        closest_idx = 0
        
        for i in range(len(path) - 1):
            p1 = np.array(path[i])
            p2 = np.array(path[i + 1])
            p = np.array([x, y])
            
            # Project onto segment
            segment = p2 - p1
            segment_len = np.linalg.norm(segment)
            
            if segment_len < 1e-6:
                continue
            
            t = max(0, min(1, np.dot(p - p1, segment) / (segment_len ** 2)))
            projection = p1 + t * segment
            
            dist = np.linalg.norm(p - projection)
            
            if dist < closest_dist:
                closest_dist = dist
                closest_point = projection
                closest_idx = i
        
        # Look ahead along path
        if closest_point is None:
            return None
        
        accumulated_dist = 0.0
        current_point = closest_point
        
        for i in range(closest_idx, len(path) - 1):
            p1 = np.array(path[i])
            p2 = np.array(path[i + 1])
            segment = p2 - p1
            segment_len = np.linalg.norm(segment)
            
            if accumulated_dist + segment_len >= self.lookahead_distance:
                # Interpolate target point
                remaining = self.lookahead_distance - accumulated_dist
                ratio = remaining / segment_len
                target = p1 + ratio * segment
                return (target[0], target[1])
            
            accumulated_dist += segment_len
        
        # Return last point if we can't lookahead far enough
        return path[-1]
    
    def compute_steering_angle(
        self,
        x: float,
        y: float,
        heading: float,
        target_x: float,
        target_y: float,
        wheelbase: float,
    ) -> float:
        """Compute steering angle to reach target.
        
        Args:
            x, y: Current position
            heading: Current heading (radians)
            target_x, target_y: Target position
            wheelbase: Robot wheelbase
            
        Returns:
            Steering angle (radians)
        """
        # Transform target to robot frame
        dx = target_x - x
        dy = target_y - y
        
        # Rotate by negative heading
        local_x = dx * np.cos(-heading) - dy * np.sin(-heading)
        local_y = dx * np.sin(-heading) + dy * np.cos(-heading)
        
        # Pure pursuit formula
        if abs(local_y) < 1e-6:
            return 0.0
        
        # Calculate turning radius
        lookahead_dist_sq = local_x**2 + local_y**2
        turning_radius = lookahead_dist_sq / (2 * local_y)
        
        # Convert to steering angle
        steering = np.arctan(wheelbase / turning_radius)
        
        return steering


class RowFollower:
    """Controller for following crop rows."""
    
    def __init__(
        self,
        row_spacing: float = 0.76,
        lookahead_distance: float = 3.0,
        kp_cross_track: float = 1.0,
        kp_heading: float = 0.5,
    ):
        self.row_spacing = row_spacing
        self.lookahead_distance = lookahead_distance
        self.kp_cross_track = kp_cross_track
        self.kp_heading = kp_heading
    
    def compute_error(
        self,
        x: float,
        y: float,
        heading: float,
        row_y: float,
        row_direction: float = 0.0,
    ) -> Tuple[float, float]:
        """Compute cross-track and heading errors.
        
        Args:
            x, y: Robot position
            heading: Robot heading
            row_y: Y-coordinate of the row center
            row_direction: Direction of row (0 = along x-axis)
            
        Returns:
            Tuple of (cross_track_error, heading_error)
        """
        # Cross-track error (perpendicular distance from row)
        cross_track_error = y - row_y
        
        # Heading error (difference from row direction)
        heading_error = self._normalize_angle(heading - row_direction)
        
        return cross_track_error, heading_error
    
    def compute_steering(
        self,
        x: float,
        y: float,
        heading: float,
        row_y: float,
        row_direction: float = 0.0,
    ) -> float:
        """Compute steering command for row following.
        
        Uses a simple proportional controller combining cross-track
        and heading errors (Stanley controller variant).
        
        Args:
            x, y: Robot position
            heading: Robot heading
            row_y: Y-coordinate of row center
            row_direction: Direction of row
            
        Returns:
            Steering angle command
        """
        cross_track_error, heading_error = self.compute_error(
            x, y, heading, row_y, row_direction
        )
        
        # Stanley-like controller
        # Correct heading error directly
        # Add cross-track correction
        velocity = 2.0  # Assume constant forward velocity
        
        cross_track_correction = np.arctan(
            self.kp_cross_track * cross_track_error / (velocity + 0.1)
        )
        
        steering = -(heading_error + cross_track_correction)
        
        return steering
    
    def find_nearest_row(self, y: float, rows: List[float]) -> Tuple[int, float]:
        """Find index and position of nearest row.
        
        Args:
            y: Robot y position
            rows: List of row y-coordinates
            
        Returns:
            Tuple of (row_index, row_y)
        """
        if not rows:
            return -1, 0.0
        
        distances = [abs(y - row_y) for row_y in rows]
        idx = int(np.argmin(distances))
        return idx, rows[idx]
    
    @staticmethod
    def _normalize_angle(angle: float) -> float:
        """Normalize angle to [-pi, pi]."""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle


class PathPlanner:
    """High-level path planning for field operations."""
    
    @staticmethod
    def generate_coverage_waypoints(
        field_size: float,
        implement_width: float,
        pattern: str = "lawn_mower",
        padding: float = 5.0,
    ) -> List[Tuple[float, float]]:
        """Generate waypoints for complete field coverage.
        
        Args:
            field_size: Size of square field
            implement_width: Width of implement
            pattern: Coverage pattern type
            padding: Boundary padding
            
        Returns:
            List of waypoints
        """
        waypoints = []
        
        half = field_size / 2 - padding
        
        if pattern == "lawn_mower":
            # Boustrophedon pattern
            num_passes = int((field_size - 2 * padding) / implement_width)
            
            for i in range(num_passes):
                x = -half + i * implement_width + implement_width / 2
                
                if i % 2 == 0:
                    waypoints.append((x, -half))
                    waypoints.append((x, half))
                else:
                    waypoints.append((x, half))
                    waypoints.append((x, -half))
        
        elif pattern == "spiral":
            # Spiral from outside in
            layers = int(half / implement_width)
            
            for layer in range(layers):
                offset = layer * implement_width
                size = half - offset
                
                corners = [
                    (-size, -size),
                    (size, -size),
                    (size, size),
                    (-size, size),
                ]
                
                if layer > 0:
                    waypoints.append(corners[0])
                
                waypoints.extend(corners)
        
        return waypoints
    
    @staticmethod
    def generate_row_waypoints(
        row_starts: List[Tuple[float, float]],
        row_ends: List[Tuple[float, float]],
    ) -> List[Tuple[float, float]]:
        """Generate waypoints for row-following pattern.
        
        Args:
            row_starts: List of row start positions
            row_ends: List of row end positions
            
        Returns:
            List of waypoints (alternating directions)
        """
        waypoints = []
        
        for i, (start, end) in enumerate(zip(row_starts, row_ends)):
            if i % 2 == 0:
                waypoints.append(start)
                waypoints.append(end)
            else:
                waypoints.append(end)
                waypoints.append(start)
        
        return waypoints
    
    @staticmethod
    def compute_path_length(path: List[Tuple[float, float]]) -> float:
        """Compute total path length.
        
        Args:
            path: List of waypoints
            
        Returns:
            Total length
        """
        if len(path) < 2:
            return 0.0
        
        total = 0.0
        for i in range(len(path) - 1):
            dx = path[i+1][0] - path[i][0]
            dy = path[i+1][1] - path[i][1]
            total += np.sqrt(dx**2 + dy**2)
        
        return total


def compute_distance_to_nearest_obstacle(
    x: float,
    y: float,
    field,
    max_range: float = 50.0,
) -> float:
    """Compute distance to nearest obstacle.
    
    Args:
        x, y: Position
        field: Field object
        max_range: Maximum search range
        
    Returns:
        Distance to nearest obstacle (max_range if none found)
    """
    min_dist = max_range
    
    for obs in field.obstacles:
        cx, cy = obs.centroid.x, obs.centroid.y
        radius = np.sqrt(obs.area / np.pi)
        
        dist = np.sqrt((x - cx)**2 + (y - cy)**2) - radius
        min_dist = min(min_dist, dist)
    
    # Check boundary
    half = field.size / 2
    dist_to_boundary = min(
        half - abs(x),
        half - abs(y)
    )
    min_dist = min(min_dist, dist_to_boundary)
    
    return max(0, min_dist)
