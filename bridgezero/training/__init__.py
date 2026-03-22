"""BridgeZero training: self-play RL pipeline, PPO, reward shaping, stability."""

from bridgezero.training.buffer import RolloutBuffer
from bridgezero.training.ppo import PPO, PPOConfig
from bridgezero.training.reward import RewardComputer, RewardPhaseConfig
from bridgezero.training.fictitious_play import CheckpointStore, CheckpointMeta
from bridgezero.training.stability import StabilityMonitor, StabilityConfig
from bridgezero.training.self_play import (
    SelfPlayWorker,
    SelfPlayTrainer,
    SelfPlayConfig,
    GameTrajectory,
    fill_buffers,
)
from bridgezero.training.probe_trainer import ProbeTrainer, ProbeTrainerConfig, ConceptProbe
from bridgezero.training.oracle_coach import OracleCoach, OracleCoachConfig

__all__ = [
    "RolloutBuffer",
    "PPO", "PPOConfig",
    "RewardComputer", "RewardPhaseConfig",
    "CheckpointStore", "CheckpointMeta",
    "StabilityMonitor", "StabilityConfig",
    "SelfPlayWorker", "SelfPlayTrainer", "SelfPlayConfig",
    "GameTrajectory", "fill_buffers",
    "ProbeTrainer", "ProbeTrainerConfig", "ConceptProbe",
    "OracleCoach", "OracleCoachConfig",
]
