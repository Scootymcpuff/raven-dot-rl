# Raven DOT RL

Reinforcement Learning Simulation for the Raven DOT Autonomous Agricultural Robot

## Overview

This repository contains a reinforcement learning simulation environment for the Raven DOT (now OMNiPOWER) autonomous agricultural robot platform. The environment is built using [PufferLib](https://github.com/pufferai/pufferlib) for high-performance vectorized training.

### Raven DOT Specifications

- **Platform**: U-shaped power platform (cab-less, driverless)
- **Navigation**: GPS-based guidance with obstacle detection
- **Operations**: Tillage, seeding, spraying, transport
- **Power**: Electric/hybrid powertrain
- **Capacity**: 24/7 autonomous operation

## Installation

```bash
# Clone repository
git clone https://github.com/Scootymcpuff/raven-dot-rl.git
cd raven-dot-rl

# Install dependencies
pip install -e .

# For CUDA support (optional but recommended)
# Install CUDA toolkit and ensure nvcc is available
```

### Requirements

- Python 3.8+
- PyTorch 2.0+
- PufferLib 2.0+
- NumPy, SciPy, Matplotlib, Shapely

## Quick Start

### Training

```bash
# Train field coverage task
python train.py --env dot_coverage --num-envs 64 --total-timesteps 10000000

# Train row following task
python train.py --env dot_row_follow --num-envs 64

# Train multi-implement mission
python train.py --env dot_multi_implement --num-envs 32
```

### Evaluation

```bash
# Evaluate trained policy
python eval.py --env dot_coverage --checkpoint checkpoints/dot_coverage_final.pt --num-episodes 10 --save-plots
```

### Visualization

```bash
# Visualize field
python visualize.py --mode field --env dot_coverage --save field.png

# Visualize coverage patterns
python visualize.py --mode coverage_pattern --pattern lawn_mower --save pattern.png

# Create animation
python visualize.py --mode animation --env dot_coverage --steps 500 --save animation.gif

# Visualize sensor readings
python visualize.py --mode sensors --env dot_coverage --save sensors.png
```

## Environment Tasks

### 1. Field Coverage (`dot_coverage`)

Navigate the field to cover as much area as possible.

- **Action Space**: [steering, throttle, implement_height]
- **Observation Space**: Position, heading, velocity, LiDAR distances, local coverage map
- **Reward**: New area covered - overlap penalty - time penalty - fuel penalty

### 2. Row Following (`dot_row_follow`)

Follow crop rows with implement engaged, avoiding crop damage.

- **Action Space**: [steering, throttle, implement_height]
- **Observation Space**: Cross-track error, heading error, row features
- **Reward**: Staying on row - deviation penalty - crop damage penalty

### 3. Multi-Implement Mission (`dot_multi_implement`)

Sequential operations: till → seed → spray.

- **Action Space**: [steering, throttle, implement_height]
- **Observation Space**: Phase indicator, coverage per phase, position
- **Reward**: Phase completion - time/fuel penalties - wrong implement penalty

## Architecture

```
raven-dot-rl/
├── raven_dot_env/
│   ├── __init__.py
│   ├── dot_env.py          # Main PufferEnv subclass
│   ├── physics.py          # Kinematic model
│   ├── field.py            # Field representation & coverage
│   ├── sensors.py          # GPS, IMU, LiDAR simulation
│   ├── navigation.py       # Path planning & controllers
│   └── config.py           # Configuration classes
├── config/
│   └── dot_default.ini     # PufferLib config
├── train.py                # Training script
├── eval.py                 # Evaluation script
├── visualize.py            # Visualization tools
├── setup.py                # Package setup
└── README.md               # This file
```

## Configuration

Environments can be configured via `DOTConfig`:

```python
from raven_dot_env.config import DOTConfig, RobotConfig, FieldConfig

config = DOTConfig(
    robot=RobotConfig(
        max_velocity=5.0,
        implement_width=12.0,
    ),
    field=FieldConfig(
        size=100.0,
        field_type="row_crop",
        row_spacing=0.76,
    ),
    task="coverage",
)

env = DOTCoverageEnv(config=config)
```

## Physics Model

The robot uses Ackermann steering kinematics:

```
dx = v * cos(heading) * dt
dy = v * sin(heading) * dt
d_heading = v / R * dt

where R = wheelbase / tan(steering_angle)
```

## Sensor Simulation

### GPS
- Standard GPS: ~10cm accuracy
- RTK-GPS: ~2cm accuracy
- 10 Hz update rate

### IMU
- Heading with drift
- Angular velocity
- Linear acceleration
- 100 Hz update rate

### LiDAR
- 360° 2D scanning
- 50m range
- 360 beams
- 10 Hz update rate

## Performance

Expected performance on modern hardware:

- **CPU (16 cores)**: ~10k FPS with 64 parallel envs
- **GPU (RTX 4090)**: ~50k+ FPS with proper batching

## Training Tips

1. **Start Simple**: Train coverage task first to validate the environment
2. **Curriculum Learning**: Start with smaller fields, gradually increase size
3. **Reward Shaping**: Dense rewards work better than sparse for initial training
4. **Vectorization**: Use as many parallel environments as your CPU allows
5. **Checkpointing**: Save checkpoints frequently for evaluation

## Citation

If you use this environment in your research:

```bibtex
@software{raven_dot_rl,
  title = {Raven DOT RL: Agricultural Robot Simulation},
  author = {Zero Human Company},
  year = {2025},
  url = {https://github.com/Scootymcpuff/raven-dot-rl}
}
```

## References

- [Raven DOT/OMNiPOWER](https://ravenind.com/products/autonomy/omnipower-3200-2)
- [PufferLib](https://github.com/pufferai/pufferlib)
- [PufferLib Docs](https://puffer.ai/docs.html)

## License

MIT License - See LICENSE file for details

## Contributing

Contributions welcome! Please open an issue or PR.

## Contact

For questions or collaboration:
- Email: belisarius313565@gmail.com
- GitHub: [Scootymcpuff](https://github.com/Scootymcpuff)

---

Built by the Zero Human Company - Autonomous systems for the productive future.
