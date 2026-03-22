"""Self-play game generation and training loop."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from bridgezero.engine import (
    Game,
    GameResult,
    deal_random,
    Direction,
    GamePhase,
    Pair,
    Vulnerability,
    Call,
    Card,
    NUM_CALLS,
)
from bridgezero.engine.state import (
    encode_bidding_observation,
    encode_play_observation,
    BIDDING_OBS_DIM,
    PLAY_OBS_DIM,
)
from bridgezero.training.buffer import RolloutBuffer
from bridgezero.training.ppo import PPO, PPOConfig
from bridgezero.training.reward import RewardComputer, RewardPhaseConfig
from bridgezero.training.fictitious_play import CheckpointStore
from bridgezero.training.stability import StabilityMonitor, StabilityConfig
from bridgezero.training.oracle_coach import OracleCoach, OracleCoachConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Game trajectory
# ---------------------------------------------------------------------------

@dataclass
class GameTrajectory:
    """All data collected from a single self-play deal.

    Bidding and card-play trajectories are stored separately because
    they feed into different policy heads and may use different
    observation encodings.
    """
    # Bidding phase
    bidding_obs: list[np.ndarray] = field(default_factory=list)
    bidding_actions: list[int] = field(default_factory=list)
    bidding_log_probs: list[float] = field(default_factory=list)
    bidding_values: list[float] = field(default_factory=list)
    bidding_directions: list[Direction] = field(default_factory=list)

    # Card play phase
    play_obs: list[np.ndarray] = field(default_factory=list)
    play_actions: list[int] = field(default_factory=list)
    play_log_probs: list[float] = field(default_factory=list)
    play_values: list[float] = field(default_factory=list)
    play_directions: list[Direction] = field(default_factory=list)

    # Terminal outcome (set after game completes)
    reward_ns: float = 0.0
    game_result: GameResult | None = None


# ---------------------------------------------------------------------------
# Network protocol expected by the worker
# ---------------------------------------------------------------------------

class PolicyNetwork(Protocol):
    def forward_policy(self, obs: torch.Tensor) -> torch.Tensor: ...
    def forward_value(self, obs: torch.Tensor) -> torch.Tensor: ...
    def parameters(self) -> Any: ...
    def eval(self) -> Any: ...
    def to(self, device: Any) -> Any: ...


# ---------------------------------------------------------------------------
# Self-Play Worker
# ---------------------------------------------------------------------------

class SelfPlayWorker:
    """Generates games using the current policy.

    Runs complete bridge deals using neural-network policies for
    bidding and card play, collecting trajectories suitable for PPO
    training.
    """

    def __init__(
        self,
        device: str | torch.device = "cpu",
        oracle_coach: OracleCoach | None = None,
        training_step: int = 0,
    ) -> None:
        self.device = torch.device(device)
        self.oracle_coach = oracle_coach
        self.training_step = training_step

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def generate_games(
        self,
        num_games: int,
        bidding_policy: nn.Module,
        play_policy: nn.Module,
        opponent_bidding: nn.Module | None = None,
        opponent_play: nn.Module | None = None,
        reward_computer: RewardComputer | None = None,
    ) -> list[GameTrajectory]:
        """Generate ``num_games`` self-play deals and return trajectories.

        NS seats use the *current* policy; EW seats use the *opponent*
        policy (from FSP).  If no opponent is provided, the current
        policy plays all four seats (pure self-play).

        Args:
            num_games: number of deals to play.
            bidding_policy: network for NS bidding.
            play_policy: network for NS card play.
            opponent_bidding: network for EW bidding (defaults to
                ``bidding_policy``).
            opponent_play: network for EW card play (defaults to
                ``play_policy``).
            reward_computer: computes phased reward.

        Returns:
            List of ``GameTrajectory`` objects.
        """
        if opponent_bidding is None:
            opponent_bidding = bidding_policy
        if opponent_play is None:
            opponent_play = play_policy
        if reward_computer is None:
            reward_computer = RewardComputer()

        bidding_policy.eval()
        play_policy.eval()
        opponent_bidding.eval()
        opponent_play.eval()

        trajectories: list[GameTrajectory] = []

        for _i in range(num_games):
            traj = self._play_one_game(
                bidding_policy,
                play_policy,
                opponent_bidding,
                opponent_play,
                reward_computer,
            )
            trajectories.append(traj)

        return trajectories

    # -----------------------------------------------------------------
    # Single-game generation
    # -----------------------------------------------------------------

    def _play_one_game(
        self,
        bid_net: nn.Module,
        play_net: nn.Module,
        opp_bid_net: nn.Module,
        opp_play_net: nn.Module,
        rc: RewardComputer,
    ) -> GameTrajectory:
        deal = deal_random()
        game = Game(deal)
        traj = GameTrajectory()

        # --- Bidding phase ---
        while game.phase == GamePhase.BIDDING:
            player = game.current_player
            hand = deal.hands[player]
            auction = game.auction

            obs = encode_bidding_observation(
                hand, auction, deal.vulnerability, player
            )
            # Oracle augmentation for value
            if self.oracle_coach is not None:
                value_obs = self.oracle_coach.make_value_obs(
                    obs, deal, player, self.training_step
                )
            else:
                value_obs = obs

            is_ns = player.pair == Pair.NS
            net = bid_net if is_ns else opp_bid_net

            action, log_prob, value = self._select_bid(
                net, obs, value_obs, auction.legal_call_mask()
            )

            # Only collect trajectory for the training side (NS)
            if is_ns:
                traj.bidding_obs.append(obs)
                traj.bidding_actions.append(action)
                traj.bidding_log_probs.append(log_prob)
                traj.bidding_values.append(value)
                traj.bidding_directions.append(player)

            call = Call.from_index(action)
            game.make_call(call)

        # --- Card play phase ---
        while game.phase == GamePhase.PLAYING:
            assert game.play_state is not None
            player = game.current_player
            acting = game.acting_player
            play_state = game.play_state

            obs = encode_play_observation(
                play_state, acting, game.auction, deal.vulnerability
            )

            is_ns = acting.pair == Pair.NS
            net = play_net if is_ns else opp_play_net

            legal_cards = play_state.legal_cards()
            legal_mask = [False] * 52
            for c in legal_cards:
                legal_mask[c.index] = True

            action, log_prob, value = self._select_card(net, obs, legal_mask)

            if is_ns:
                traj.play_obs.append(obs)
                traj.play_actions.append(action)
                traj.play_log_probs.append(log_prob)
                traj.play_values.append(value)
                traj.play_directions.append(acting)

            card = Card.from_index(action)
            game.play_card(card)

        # --- Compute reward ---
        result = game.result()
        traj.game_result = result

        if result.contract is not None:
            reward = rc.compute(
                result.contract,
                deal,
                result.declarer_tricks,
                self.training_step,
                deal.vulnerability,
            )
            # Convert to NS perspective
            if result.contract.declarer.pair == Pair.EW:
                reward = -reward
        else:
            reward = 0.0

        traj.reward_ns = reward
        return traj

    # -----------------------------------------------------------------
    # Action selection helpers
    # -----------------------------------------------------------------

    @torch.no_grad()
    def _select_bid(
        self,
        net: nn.Module,
        obs: np.ndarray,
        value_obs: np.ndarray,
        legal_mask: list[bool],
    ) -> tuple[int, float, float]:
        """Select a bid action from the policy network.

        Returns (action_index, log_prob, value_estimate).
        """
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        val_obs_t = torch.tensor(value_obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        logits = net.forward_policy(obs_t)  # (1, NUM_CALLS)
        value = net.forward_value(val_obs_t).squeeze().item()

        # Mask illegal actions
        mask_t = torch.tensor(legal_mask, dtype=torch.bool, device=self.device)
        logits[0, ~mask_t] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action).item()

        return action.item(), log_prob, value

    @torch.no_grad()
    def _select_card(
        self,
        net: nn.Module,
        obs: np.ndarray,
        legal_mask: list[bool],
    ) -> tuple[int, float, float]:
        """Select a card action from the policy network.

        Returns (card_index, log_prob, value_estimate).
        """
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        logits = net.forward_policy(obs_t)  # (1, 52)
        value = net.forward_value(obs_t).squeeze().item()

        mask_t = torch.tensor(legal_mask, dtype=torch.bool, device=self.device)
        logits[0, ~mask_t] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action).item()

        return action.item(), log_prob, value


# ---------------------------------------------------------------------------
# Helper: fill rollout buffers from trajectories
# ---------------------------------------------------------------------------

def fill_buffers(
    trajectories: list[GameTrajectory],
    bidding_buffer: RolloutBuffer,
    play_buffer: RolloutBuffer,
) -> None:
    """Transfer trajectory data into PPO rollout buffers.

    The terminal reward of each game is assigned to every timestep as
    the per-step reward (bridge is episodic: intermediate rewards are
    zero, the final reward is the game score).  The advantage
    computation via GAE will handle credit assignment.
    """
    for traj in trajectories:
        reward_ns = traj.reward_ns
        n_bid = len(traj.bidding_actions)
        n_play = len(traj.play_actions)

        # Bidding: reward assigned only at last bidding step, 0 elsewhere.
        for i in range(n_bid):
            is_last = (i == n_bid - 1)
            bidding_buffer.add(
                obs=traj.bidding_obs[i],
                action=traj.bidding_actions[i],
                log_prob=traj.bidding_log_probs[i],
                value=traj.bidding_values[i],
                reward=reward_ns if is_last else 0.0,
                done=is_last and n_play == 0,  # done if passed out
            )

        # Card play: reward assigned only at last play step, 0 elsewhere.
        for i in range(n_play):
            is_last = (i == n_play - 1)
            play_buffer.add(
                obs=traj.play_obs[i],
                action=traj.play_actions[i],
                log_prob=traj.play_log_probs[i],
                value=traj.play_values[i],
                reward=reward_ns if is_last else 0.0,
                done=is_last,
            )


# ---------------------------------------------------------------------------
# Self-Play Trainer  (main loop)
# ---------------------------------------------------------------------------

@dataclass
class SelfPlayConfig:
    num_games_per_step: int = 512
    ppo_batch_size: int = 256
    checkpoint_interval: int = 100
    probe_retrain_interval: int = 200
    convention_mine_interval: int = 500
    drift_detect_interval: int = 100
    total_steps: int = 10_000
    gae_gamma: float = 1.0
    gae_lambda: float = 0.95
    checkpoint_dir: str = "checkpoints"
    device: str = "cpu"


class SelfPlayTrainer:
    """Main training loop orchestrating self-play, PPO, stability, FSP.

    For each step:
        1. Sample opponent from FSP checkpoint store
        2. Generate games via SelfPlayWorker
        3. Fill RolloutBuffer
        4. PPO update
        5. Stability checks
        6. Periodic: probe retraining, convention mining, drift detection
        7. Checkpoint

    Usage::

        trainer = SelfPlayTrainer(
            bidding_net=bidding_net,
            play_net=play_net,
            config=SelfPlayConfig(device="cuda"),
        )
        trainer.train()
    """

    def __init__(
        self,
        bidding_net: nn.Module,
        play_net: nn.Module,
        config: SelfPlayConfig | None = None,
        ppo_config: PPOConfig | None = None,
        reward_config: RewardPhaseConfig | None = None,
        stability_config: StabilityConfig | None = None,
        oracle_config: OracleCoachConfig | None = None,
        checkpoint_store: CheckpointStore | None = None,
        probe_trainer: Any | None = None,
    ) -> None:
        self.cfg = config or SelfPlayConfig()
        self.device = torch.device(self.cfg.device)

        # Networks
        self.bidding_net = bidding_net.to(self.device)
        self.play_net = play_net.to(self.device)

        # Components
        self.bidding_ppo = PPO(ppo_config, device=self.device)
        self.play_ppo = PPO(ppo_config, device=self.device)
        self.reward_computer = RewardComputer(reward_config)
        self.stability = StabilityMonitor(stability_config)
        self.oracle_coach = OracleCoach(oracle_config)
        self.checkpoint_store = checkpoint_store or CheckpointStore(
            root_dir=Path(self.cfg.checkpoint_dir) / "fsp"
        )
        self.probe_trainer = probe_trainer

        # Buffers
        self.bidding_buffer = RolloutBuffer()
        self.play_buffer = RolloutBuffer()

        # Logging
        self._metrics_history: list[dict[str, float]] = []

    # -----------------------------------------------------------------
    # Main training loop
    # -----------------------------------------------------------------

    def train(self, start_step: int = 1) -> None:
        """Run the full self-play training loop."""
        logger.info("Starting self-play training from step %d", start_step)

        base_bid_lr = self.bidding_ppo.cfg.learning_rate
        base_play_lr = self.play_ppo.cfg.learning_rate

        for step in range(start_step, self.cfg.total_steps + 1):
            t0 = time.time()
            step_metrics: dict[str, float] = {"step": float(step)}

            # 1. Sample opponent from FSP store
            opponent_bidding, opponent_play = self._load_opponent()

            # 2. Generate games
            worker = SelfPlayWorker(
                device=self.device,
                oracle_coach=self.oracle_coach,
                training_step=step,
            )
            trajectories = worker.generate_games(
                num_games=self.cfg.num_games_per_step,
                bidding_policy=self.bidding_net,
                play_policy=self.play_net,
                opponent_bidding=opponent_bidding,
                opponent_play=opponent_play,
                reward_computer=self.reward_computer,
            )

            # 3. Fill buffers
            self.bidding_buffer.clear()
            self.play_buffer.clear()
            fill_buffers(trajectories, self.bidding_buffer, self.play_buffer)

            # 4. PPO updates
            bid_metrics = self._ppo_update(
                self.bidding_buffer, self.bidding_net, self.bidding_ppo, "bid"
            )
            play_metrics = self._ppo_update(
                self.play_buffer, self.play_net, self.play_ppo, "play"
            )
            step_metrics.update(bid_metrics)
            step_metrics.update(play_metrics)

            # 5. Stability checks
            self.stability.update_ema(self.bidding_net)
            self.stability.update_ema(self.play_net)

            if self.stability.should_halve_lr:
                self.bidding_ppo.set_learning_rate(base_bid_lr / 2)
                self.play_ppo.set_learning_rate(base_play_lr / 2)
            else:
                self.bidding_ppo.set_learning_rate(base_bid_lr)
                self.play_ppo.set_learning_rate(base_play_lr)

            # 6. Periodic tasks
            if self.probe_trainer is not None and step % self.cfg.probe_retrain_interval == 0:
                probe_metrics = self.probe_trainer.retrain()
                step_metrics.update(probe_metrics)

            # 7. Checkpoint
            if step % self.cfg.checkpoint_interval == 0:
                self._save_checkpoint(step)

            # Timing and logging
            elapsed = time.time() - t0
            step_metrics["time_sec"] = elapsed
            step_metrics["reward_phase"] = float(self.reward_computer.current_phase(step))
            step_metrics["oracle_prob"] = self.oracle_coach.oracle_prob(step)
            step_metrics["fsp_pool_size"] = float(self.checkpoint_store.size)

            avg_reward = np.mean([t.reward_ns for t in trajectories]) if trajectories else 0.0
            step_metrics["avg_reward_ns"] = float(avg_reward)

            self._metrics_history.append(step_metrics)
            self._log_step(step, step_metrics)

    # -----------------------------------------------------------------
    # PPO update for one buffer / network
    # -----------------------------------------------------------------

    def _ppo_update(
        self,
        buffer: RolloutBuffer,
        network: nn.Module,
        ppo: PPO,
        prefix: str,
    ) -> dict[str, float]:
        """Run PPO update and return prefixed metrics."""
        if buffer.size == 0:
            return {}

        buffer.compute_returns_and_advantages(
            last_value=0.0,
            gamma=self.cfg.gae_gamma,
            gae_lambda=self.cfg.gae_lambda,
        )

        network.train()
        raw = ppo.update(buffer, network, batch_size=self.cfg.ppo_batch_size)

        # Check gradients for spikes
        spike = self.stability.check_gradients(network)
        raw["grad_spike"] = float(spike)

        # Prefix all keys
        return {f"{prefix}/{k}": v for k, v in raw.items()}

    # -----------------------------------------------------------------
    # Opponent loading
    # -----------------------------------------------------------------

    def _load_opponent(self) -> tuple[nn.Module, nn.Module]:
        """Load an opponent from the FSP store, or use current policy."""
        if self.checkpoint_store.size == 0:
            # No checkpoints yet -- self-play with current policy
            opp_bid = copy.deepcopy(self.bidding_net)
            opp_play = copy.deepcopy(self.play_net)
            opp_bid.eval()
            opp_play.eval()
            return opp_bid, opp_play

        path = self.checkpoint_store.sample()
        try:
            state = torch.load(path, map_location=self.device, weights_only=False)
            opp_bid = copy.deepcopy(self.bidding_net)
            opp_play = copy.deepcopy(self.play_net)

            if "bidding_state_dict" in state:
                opp_bid.load_state_dict(state["bidding_state_dict"])
            elif "model_state_dict" in state:
                opp_bid.load_state_dict(state["model_state_dict"])

            if "play_state_dict" in state:
                opp_play.load_state_dict(state["play_state_dict"])
            elif "model_state_dict" in state:
                # Single-network checkpoint -- use same weights for play
                opp_play.load_state_dict(state["model_state_dict"])

            opp_bid.eval()
            opp_play.eval()
            return opp_bid, opp_play
        except Exception as e:
            logger.warning("Failed to load opponent from %s: %s", path, e)
            opp_bid = copy.deepcopy(self.bidding_net)
            opp_play = copy.deepcopy(self.play_net)
            opp_bid.eval()
            opp_play.eval()
            return opp_bid, opp_play

    # -----------------------------------------------------------------
    # Checkpointing
    # -----------------------------------------------------------------

    def _save_checkpoint(self, step: int) -> None:
        ckpt_dir = Path(self.cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        path = ckpt_dir / f"selfplay_step{step:06d}.pt"
        payload = {
            "step": step,
            "bidding_state_dict": self.bidding_net.state_dict(),
            "play_state_dict": self.play_net.state_dict(),
        }
        torch.save(payload, path)
        self.checkpoint_store.add(path, step=step)
        logger.info("Checkpoint saved: %s", path)

    # -----------------------------------------------------------------
    # Logging
    # -----------------------------------------------------------------

    def _log_step(self, step: int, m: dict[str, float]) -> None:
        reward = m.get("avg_reward_ns", 0.0)
        bid_loss = m.get("bid/total_loss", 0.0)
        play_loss = m.get("play/total_loss", 0.0)
        elapsed = m.get("time_sec", 0.0)
        phase = int(m.get("reward_phase", 0))
        logger.info(
            "Step %5d | reward=%.4f | bid_loss=%.4f | play_loss=%.4f | "
            "phase=%d | %.1fs",
            step, reward, bid_loss, play_loss, phase, elapsed,
        )

    @property
    def metrics_history(self) -> list[dict[str, float]]:
        return self._metrics_history
