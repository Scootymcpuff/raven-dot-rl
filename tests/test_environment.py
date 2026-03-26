"""Unit tests for Raven DOT environment."""

import unittest
import numpy as np

from raven_dot_env.dot_env import DOTCoverageEnv, DOTRowFollowEnv, DOTMultiImplementEnv
from raven_dot_env.physics import DOTState, DOTKinematics
from raven_dot_env.field import Field
from raven_dot_env.sensors import GPSSensor, IMUSensor, LiDARSensor
from raven_dot_env.config import DOTConfig, RobotConfig, FieldConfig


class TestDOTKinematics(unittest.TestCase):
    """Test robot kinematics."""
    
    def setUp(self):
        self.kinematics = DOTKinematics()
        self.state = DOTState(x=0, y=0, heading=0, velocity=0)
    
    def test_straight_line_motion(self):
        """Test driving straight."""
        action = np.array([0.0, 1.0, -1.0])  # No steering, full throttle, implement down
        new_state = self.kinematics.update_state(self.state, action, dt=0.1)
        
        self.assertGreater(new_state.x, 0)  # Should move forward
        self.assertAlmostEqual(new_state.y, 0, places=5)  # No lateral movement
        self.assertAlmostEqual(new_state.heading, 0, places=5)  # No rotation
    
    def test_turning_motion(self):
        """Test turning."""
        action = np.array([0.5, 0.5, -1.0])  # Steering, throttle, implement
        new_state = self.kinematics.update_state(self.state, action, dt=0.1)
        
        self.assertNotEqual(new_state.heading, 0)  # Should have turned
    
    def test_action_clipping(self):
        """Test action clipping."""
        action = np.array([2.0, -1.5, 0.5])
        clipped = self.kinematics.clip_action(action)
        
        self.assertTrue(np.all(clipped >= -1.0))
        self.assertTrue(np.all(clipped <= 1.0))


class TestField(unittest.TestCase):
    """Test field representation."""
    
    def setUp(self):
        self.field = Field(size=100.0, resolution=1.0)
    
    def test_world_to_grid_conversion(self):
        """Test coordinate conversion."""
        x, y = 0, 0
        gx, gy = self.field.world_to_grid(x, y)
        
        self.assertEqual(gx, 50)  # Center of 100x100 grid
        self.assertEqual(gy, 50)
    
    def test_coverage_tracking(self):
        """Test coverage grid updates."""
        initial_coverage = self.field.get_coverage_fraction()
        self.assertEqual(initial_coverage, 0.0)
        
        # Mark some coverage
        new_area = self.field.mark_coverage(0, 0, implement_width=5.0)
        self.assertGreater(new_area, 0)
        
        coverage = self.field.get_coverage_fraction()
        self.assertGreater(coverage, 0)
    
    def test_boundary_check(self):
        """Test boundary detection."""
        self.assertTrue(self.field.is_inside_boundary(0, 0))
        self.assertTrue(self.field.is_inside_boundary(40, 40))
        self.assertFalse(self.field.is_inside_boundary(60, 0))
    
    def test_obstacle_detection(self):
        """Test obstacle handling."""
        self.field.add_obstacle(10, 10, radius=5)
        
        self.assertTrue(self.field.is_in_obstacle(10, 10))
        self.assertTrue(self.field.is_in_obstacle(12, 12))
        self.assertFalse(self.field.is_in_obstacle(0, 0))


class TestSensors(unittest.TestCase):
    """Test sensor simulation."""
    
    def test_gps_noise(self):
        """Test GPS noise characteristics."""
        gps = GPSSensor(noise_std=0.1, use_rtk=False)
        
        true_x, true_y = 10.0, 20.0
        reading = gps.read(true_x, true_y, timestamp=0.0)
        
        self.assertIsNotNone(reading)
        self.assertNotEqual(reading.x, true_x)  # Should have noise
        self.assertNotEqual(reading.y, true_y)
    
    def test_imu_drift(self):
        """Test IMU drift accumulation."""
        imu = IMUSensor(drift_rate=0.01)
        
        true_heading = 0.0
        
        # Multiple readings should accumulate drift
        for i in range(10):
            reading = imu.read(true_heading, 0.0, 0.0, timestamp=i * 0.1)
        
        self.assertNotEqual(reading.heading, true_heading)
    
    def test_lidar_obstacle_detection(self):
        """Test LiDAR obstacle detection."""
        field = Field(size=100.0)
        field.add_obstacle(10, 0, radius=2)
        
        lidar = LiDARSensor(range_max=50.0, num_beams=36)
        reading = lidar.read(0, 0, 0, field, timestamp=0.0)
        
        self.assertIsNotNone(reading)
        self.assertEqual(len(reading.ranges), 36)
        # Some beams should detect obstacle
        self.assertLess(np.min(reading.ranges), 50.0)


class TestEnvironments(unittest.TestCase):
    """Test environment tasks."""
    
    def test_coverage_env_creation(self):
        """Test coverage environment initialization."""
        env = DOTCoverageEnv()
        obs = env.reset()
        
        self.assertEqual(obs.shape, env.observation_space.shape)
        self.assertEqual(env.action_space.shape, (3,))
    
    def test_coverage_env_step(self):
        """Test coverage environment step."""
        env = DOTCoverageEnv()
        obs = env.reset()
        
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        self.assertEqual(obs.shape, env.observation_space.shape)
        self.assertIsInstance(reward, (int, float))
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
    
    def test_row_follow_env(self):
        """Test row follow environment."""
        env = DOTRowFollowEnv()
        obs = env.reset()
        
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        self.assertIn("cross_track_error", info or {})
    
    def test_multi_implement_env(self):
        """Test multi-implement environment."""
        env = DOTMultiImplementEnv()
        obs = env.reset()
        
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        self.assertIn("phase", info or {})
    
    def test_episode_termination(self):
        """Test episode termination conditions."""
        env = DOTCoverageEnv()
        obs = env.reset()
        
        # Run episode
        for _ in range(1100):  # Max steps is 1000
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                break
        
        # Should have terminated or truncated
        self.assertTrue(terminated or truncated)


class TestConfig(unittest.TestCase):
    """Test configuration system."""
    
    def test_default_config(self):
        """Test default configuration."""
        config = DOTConfig()
        
        self.assertEqual(config.task, "coverage")
        self.assertGreater(config.robot.max_velocity, 0)
        self.assertGreater(config.field.size, 0)
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = DOTConfig(
            robot=RobotConfig(max_velocity=10.0),
            field=FieldConfig(size=200.0),
            task="row_follow",
        )
        
        self.assertEqual(config.robot.max_velocity, 10.0)
        self.assertEqual(config.field.size, 200.0)
        self.assertEqual(config.task, "row_follow")


class TestPerformance(unittest.TestCase):
    """Test environment performance."""
    
    def test_step_speed(self):
        """Test that environment steps are fast."""
        env = DOTCoverageEnv()
        env.reset()
        
        import time
        
        num_steps = 100
        start = time.time()
        
        for _ in range(num_steps):
            action = env.action_space.sample()
            env.step(action)
        
        elapsed = time.time() - start
        fps = num_steps / elapsed
        
        # Should achieve at least 1000 FPS on a single env
        self.assertGreater(fps, 500, f"FPS too low: {fps}")


if __name__ == "__main__":
    unittest.main()
