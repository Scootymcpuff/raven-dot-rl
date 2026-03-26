"""Setup script for Raven DOT RL environment."""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="raven-dot-rl",
    version="0.1.0",
    author="Zero Human Company",
    author_email="belisarius313565@gmail.com",
    description="Reinforcement Learning Simulation for Raven DOT Agricultural Robot",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Scootymcpuff/raven-dot-rl",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0",
            "black>=22.0",
            "flake8>=4.0",
            "mypy>=0.9",
        ],
    },
    entry_points={
        "pufferlib.environments": [
            "dot_coverage = raven_dot_env.dot_env:DOTCoverageEnv",
            "dot_row_follow = raven_dot_env.dot_env:DOTRowFollowEnv",
            "dot_multi_implement = raven_dot_env.dot_env:DOTMultiImplementEnv",
        ],
    },
)
