"""Field representation and coverage tracking for agricultural environments."""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import json

# Optional shapely import
try:
    from shapely.geometry import Polygon, Point, LineString
    from shapely.ops import unary_union
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False
    Polygon = None
    Point = None
    LineString = None


@dataclass
class RowCropPattern:
    """Definition of a row crop pattern."""
    
    start_x: float
    start_y: float
    row_length: float
    row_spacing: float
    num_rows: int
    orientation: float = 0.0  # Radians, 0 = horizontal rows
    
    def get_row_lines(self):
        """Get line objects for each row."""
        rows = []
        cos_o = np.cos(self.orientation)
        sin_o = np.sin(self.orientation)
        
        for i in range(self.num_rows):
            # Calculate row start and end
            offset_x = -sin_o * i * self.row_spacing
            offset_y = cos_o * i * self.row_spacing
            
            start = (self.start_x + offset_x, self.start_y + offset_y)
            end = (
                self.start_x + offset_x + cos_o * self.row_length,
                self.start_y + offset_y + sin_o * self.row_length
            )
            
            if HAS_SHAPELY:
                rows.append(LineString([start, end]))
            else:
                rows.append((start, end))  # Simple tuple
        
        return rows
    
    def get_row_points(self) -> np.ndarray:
        """Get points along rows for waypoint generation."""
        points = []
        cos_o = np.cos(self.orientation)
        sin_o = np.sin(self.orientation)
        
        for i in range(self.num_rows):
            offset_x = -sin_o * i * self.row_spacing
            offset_y = cos_o * i * self.row_spacing
            
            # Sample points along row
            for t in np.linspace(0, 1, 20):
                x = self.start_x + offset_x + cos_o * self.row_length * t
                y = self.start_y + offset_y + sin_o * self.row_length * t
                points.append([x, y])
        
        return np.array(points)


class Field:
    """Agricultural field representation with coverage tracking."""
    
    def __init__(
        self,
        size: float = 100.0,
        resolution: float = 0.5,
        field_type: str = "open",
        boundary_padding: float = 5.0,
    ):
        self.size = size
        self.resolution = resolution
        self.field_type = field_type
        self.boundary_padding = boundary_padding
        
        # Grid dimensions
        self.grid_size = int(size / resolution)
        
        # Coverage grid: 0 = uncovered, 1 = covered
        self.coverage_grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.visited_grid = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        
        # Field boundary
        self.boundary = self._create_boundary()
        
        # Obstacles (rocks, trees, etc.)
        self.obstacles: List[Polygon] = []
        
        # Row crop pattern (if applicable)
        self.row_pattern: Optional[RowCropPattern] = None
        if field_type == "row_crop":
            self._create_row_pattern()
        
        # Statistics
        self.total_area = size * size
        self.covered_area = 0.0
        self.total_distance = 0.0
    
    def _create_boundary(self):
        """Create field boundary polygon."""
        half = self.size / 2
        # Simple rectangle bounds
        self.boundary_bounds = (-half, half, -half, half)  # x_min, x_max, y_min, y_max
        
        if HAS_SHAPELY:
            return Polygon([
                (-half, -half),
                (half, -half),
                (half, half),
                (-half, half),
            ])
        return None
    
    def _create_row_pattern(self):
        """Create default row crop pattern."""
        self.row_pattern = RowCropPattern(
            start_x=-self.size / 2 + self.boundary_padding,
            start_y=-self.size / 2 + self.boundary_padding,
            row_length=self.size - 2 * self.boundary_padding,
            row_spacing=0.76,  # Standard corn spacing
            num_rows=int((self.size - 2 * self.boundary_padding) / 0.76),
            orientation=0.0,  # Horizontal rows
        )
    
    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to grid indices."""
        # Shift to positive indices
        gx = int((x + self.size / 2) / self.resolution)
        gy = int((y + self.size / 2) / self.resolution)
        
        # Clip to grid bounds
        gx = np.clip(gx, 0, self.grid_size - 1)
        gy = np.clip(gy, 0, self.grid_size - 1)
        
        return gx, gy
    
    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        """Convert grid indices to world coordinates."""
        x = gx * self.resolution - self.size / 2
        y = gy * self.resolution - self.size / 2
        return x, y
    
    def is_inside_boundary(self, x: float, y: float) -> bool:
        """Check if point is inside field boundary."""
        if HAS_SHAPELY and self.boundary is not None:
            return self.boundary.contains(Point(x, y))
        # Fallback to simple bounds check
        x_min, x_max, y_min, y_max = self.boundary_bounds
        return x_min <= x <= x_max and y_min <= y <= y_max
    
    def is_in_obstacle(self, x: float, y: float) -> bool:
        """Check if point is in an obstacle."""
        if HAS_SHAPELY:
            point = Point(x, y)
            for obs in self.obstacles:
                if obs.contains(point):
                    return True
        else:
            # Fallback: simple circle obstacles
            for obs in self.obstacles:
                cx, cy, r = obs['x'], obs['y'], obs['r']
                if (x - cx)**2 + (y - cy)**2 <= r**2:
                    return True
        return False
    
    def is_valid_position(self, x: float, y: float) -> bool:
        """Check if position is valid (inside boundary, not in obstacle)."""
        return self.is_inside_boundary(x, y) and not self.is_in_obstacle(x, y)
    
    def mark_coverage(
        self, x: float, y: float, implement_width: float, new_only: bool = True
    ) -> float:
        """Mark area as covered by implement.
        
        Args:
            x, y: Robot position
            implement_width: Width of implement
            new_only: If True, only count newly covered area
            
        Returns:
            New area covered (square meters)
        """
        # Convert to grid coordinates
        gx, gy = self.world_to_grid(x, y)
        
        # Calculate grid radius for implement width
        grid_radius = int(implement_width / (2 * self.resolution)) + 1
        
        new_coverage = 0.0
        
        # Mark coverage in circular area
        for dx in range(-grid_radius, grid_radius + 1):
            for dy in range(-grid_radius, grid_radius + 1):
                nx, ny = gx + dx, gy + dy
                
                # Check bounds
                if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                    # Check distance
                    dist = np.sqrt(dx**2 + dy**2) * self.resolution
                    if dist <= implement_width / 2:
                        if new_only and self.coverage_grid[ny, nx] == 0:
                            new_coverage += self.resolution ** 2
                        self.coverage_grid[ny, nx] = 1.0
        
        self.covered_area += new_coverage
        return new_coverage
    
    def mark_visited(self, x: float, y: float):
        """Mark position as visited by robot."""
        gx, gy = self.world_to_grid(x, y)
        self.visited_grid[gy, gx] = 1.0
    
    def get_coverage_percentage(self) -> float:
        """Get percentage of field covered."""
        if self.total_area == 0:
            return 0.0
        return (self.covered_area / self.total_area) * 100.0
    
    def get_coverage_fraction(self) -> float:
        """Get fraction of field covered [0, 1]."""
        return self.covered_area / self.total_area if self.total_area > 0 else 0.0
    
    def get_coverage_observation(self) -> np.ndarray:
        """Get coverage grid as observation (can be downsampled)."""
        # Return flattened or downsampled coverage grid
        if self.grid_size > 64:
            # Downsample for observation
            factor = self.grid_size // 64
            downsampled = self.coverage_grid[::factor, ::factor]
            return downsampled.flatten()
        return self.coverage_grid.flatten()
    
    def get_local_coverage(
        self, x: float, y: float, heading: float, 
        local_size: float = 20.0, resolution: float = 1.0
    ) -> np.ndarray:
        """Get local coverage map centered on robot, oriented with heading.
        
        Args:
            x, y: Robot position
            heading: Robot heading (radians)
            local_size: Size of local map (meters)
            resolution: Resolution of local map (meters per cell)
            
        Returns:
            2D array of local coverage
        """
        cells = int(local_size / resolution)
        local_map = np.zeros((cells, cells), dtype=np.float32)
        
        cos_h = np.cos(heading)
        sin_h = np.sin(heading)
        
        half = local_size / 2
        
        for i in range(cells):
            for j in range(cells):
                # Local coordinates (robot-centered)
                lx = (j - cells // 2) * resolution
                ly = (i - cells // 2) * resolution + half / 2  # Look ahead
                
                # Transform to world coordinates
                wx = x + lx * cos_h - ly * sin_h
                wy = y + lx * sin_h + ly * cos_h
                
                # Sample coverage
                gx, gy = self.world_to_grid(wx, wy)
                if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                    local_map[i, j] = self.coverage_grid[gy, gx]
        
        return local_map
    
    def add_obstacle(self, x: float, y: float, radius: float):
        """Add circular obstacle to field."""
        if HAS_SHAPELY:
            obstacle = Point(x, y).buffer(radius)
            self.obstacles.append(obstacle)
        else:
            # Store as dict for fallback
            self.obstacles.append({'x': x, 'y': y, 'r': radius})
    
    def reset(self):
        """Reset field coverage."""
        self.coverage_grid.fill(0)
        self.visited_grid.fill(0)
        self.covered_area = 0.0
        self.total_distance = 0.0
    
    def save(self, filepath: str):
        """Save field configuration to JSON."""
        obstacles_data = []
        for obs in self.obstacles:
            if HAS_SHAPELY:
                obstacles_data.append({
                    "x": obs.centroid.x,
                    "y": obs.centroid.y,
                    "radius": np.sqrt(obs.area / np.pi)
                })
            else:
                obstacles_data.append({
                    "x": obs["x"],
                    "y": obs["y"],
                    "radius": obs["r"]
                })
        
        data = {
            "size": self.size,
            "resolution": self.resolution,
            "field_type": self.field_type,
            "boundary_padding": self.boundary_padding,
            "obstacles": obstacles_data,
        }
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> "Field":
        """Load field configuration from JSON."""
        with open(filepath, "r") as f:
            data = json.load(f)
        
        field = cls(
            size=data["size"],
            resolution=data["resolution"],
            field_type=data["field_type"],
            boundary_padding=data["boundary_padding"],
        )
        
        for obs in data.get("obstacles", []):
            field.add_obstacle(obs["x"], obs["y"], obs["radius"])
        
        return field


class CoveragePathPlanner:
    """Path planning algorithms for field coverage."""
    
    @staticmethod
    def generate_boustrophedon_path(
        field: Field,
        implement_width: float,
        start_corner: str = "bottom_left",
    ) -> List[Tuple[float, float]]:
        """Generate a boustrophedon (lawn-mower) coverage path.
        
        Args:
            field: Field object
            implement_width: Width of the implement
            start_corner: Which corner to start from
            
        Returns:
            List of waypoints (x, y)
        """
        waypoints = []
        
        half = field.size / 2 - field.boundary_padding
        num_strips = int((field.size - 2 * field.boundary_padding) / implement_width)
        
        # Generate strips
        for i in range(num_strips):
            x = -half + i * implement_width + implement_width / 2
            
            if i % 2 == 0:
                # Go up
                waypoints.append((x, -half))
                waypoints.append((x, half))
            else:
                # Go down
                waypoints.append((x, half))
                waypoints.append((x, -half))
        
        return waypoints
    
    @staticmethod
    def generate_spiral_path(
        field: Field,
        implement_width: float,
    ) -> List[Tuple[float, float]]:
        """Generate a spiral coverage path from outside in.
        
        Args:
            field: Field object
            implement_width: Width of implement
            
        Returns:
            List of waypoints
        """
        waypoints = []
        
        half = field.size / 2 - field.boundary_padding
        layers = int(half / implement_width)
        
        for layer in range(layers):
            offset = layer * implement_width
            size = half - offset
            
            # Four corners of this layer
            corners = [
                (-size, -size),  # bottom-left
                (size, -size),   # bottom-right
                (size, size),    # top-right
                (-size, size),   # top-left
            ]
            
            if layer > 0:
                # Connect from previous layer
                waypoints.append(corners[0])
            
            waypoints.extend(corners)
        
        return waypoints
    
    @staticmethod
    def compute_coverage_reward(
        field: Field,
        new_coverage: float,
        overlap_penalty: bool = True,
    ) -> float:
        """Compute reward for coverage action.
        
        Args:
            field: Field object
            new_coverage: New area covered
            overlap_penalty: Whether to penalize overlap
            
        Returns:
            Reward value
        """
        reward = new_coverage
        
        if overlap_penalty:
            # Penalty for low efficiency
            coverage_frac = field.get_coverage_fraction()
            if coverage_frac > 0.9:
                # Extra bonus for near-completion
                reward += 10.0
        
        return reward
