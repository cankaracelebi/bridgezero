"""Population-based training: maintain diverse agents, evolve conventions.

Manages a population of agents that train via self-play, evaluated through
round-robin duplicate tournaments, and evolved by replacing the weakest
agents with mutated copies of the strongest.

This implements Phase 3 of the BridgeZero training pipeline.
"""

from __future__ import annotations

import copy
import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from bridgezero.engine.types import Deal, Direction, Vulnerability
from bridgezero.engine.deck import deal_random
from bridgezero.engine.game import Game, GamePhase
from bridgezero.engine.scoring import score_to_imps
from bridgezero.agents.base import Agent
from bridgezero.agents.rule_agent import RuleAgent
from bridgezero.evaluation.duplicate import DuplicateMatch, DuplicateResult
from bridgezero.evaluation.elo_tracker import EloTracker
from bridgezero.training.curriculum import CurriculumScheduler

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PopulationConfig:
    """Configuration for population-based training."""
    population_size: int = 8
    envs_per_agent: int = 256
    mutation_sigma: float = 0.01
    mutation_lr_jitter: float = 0.2
    mutation_entropy_jitter: float = 0.2
    ppo_steps_per_round: int = 50
    round_robin_deals: int = 100
    replace_fraction: float = 0.25  # bottom 25% replaced each round
    total_rounds: int = 500
    checkpoint_dir: str = "data/checkpoints/population"
    checkpoint_interval: int = 50
    seed: int = 42


# ---------------------------------------------------------------------------
# AgentSlot: wraps an agent with metadata
# ---------------------------------------------------------------------------

@dataclass
class AgentSlot:
    """One slot in the population."""
    agent_id: int
    agent: Agent
    network: Optional[nn.Module] = None  # underlying neural network if any
    learning_rate: float = 1e-6
    entropy_coeff: float = 0.001
    generation: int = 0
    parent_id: Optional[int] = None

    def __repr__(self) -> str:
        return f"AgentSlot(id={self.agent_id}, gen={self.generation}, lr={self.learning_rate:.1e})"


# ---------------------------------------------------------------------------
# PopulationTrainer
# ---------------------------------------------------------------------------

class PopulationTrainer:
    """Manages a population of agents with evolutionary training.

    Lifecycle:
      1. initialize(base_checkpoint) -- create initial population from a checkpoint.
      2. round_robin(num_deals)      -- evaluate all pairs, update Elo.
      3. evolve()                    -- replace bottom agents with mutated top agents.
      4. train_step(agent_idx)       -- one PPO step for a single agent.
      5. run(num_rounds)             -- full training loop.

    Usage::

        trainer = PopulationTrainer(config)
        trainer.initialize()
        trainer.run(num_rounds=500)
    """

    def __init__(self, config: PopulationConfig | None = None) -> None:
        self.cfg = config or PopulationConfig()
        self.rng = random.Random(self.cfg.seed)
        self.np_rng = np.random.default_rng(self.cfg.seed)

        self.population: list[AgentSlot] = []
        self.elo = EloTracker()
        self.curriculum = CurriculumScheduler(
            total_steps=self.cfg.total_rounds * self.cfg.ppo_steps_per_round,
            seed=self.cfg.seed,
        )
        self._duplicate = DuplicateMatch()
        self._global_step = 0
        self._round = 0
        self._next_agent_id = 0

    # -----------------------------------------------------------------
    # Initialization
    # -----------------------------------------------------------------

    def initialize(
        self,
        base_checkpoint: Optional[str] = None,
    ) -> None:
        """Create initial population.

        If base_checkpoint is provided and contains a neural network state,
        each agent is initialized from that checkpoint with small random
        perturbations.  Otherwise, uses RuleAgent as the base.

        Args:
            base_checkpoint: Path to a saved checkpoint (optional).
        """
        logger.info(
            "Initializing population of %d agents.", self.cfg.population_size
        )

        base_network = None
        if base_checkpoint is not None and HAS_TORCH:
            try:
                base_network = torch.load(base_checkpoint, map_location="cpu", weights_only=False)
                logger.info("Loaded base checkpoint: %s", base_checkpoint)
            except Exception as e:
                logger.warning("Failed to load checkpoint %s: %s", base_checkpoint, e)

        self.population.clear()
        self.elo.reset()

        for i in range(self.cfg.population_size):
            agent_id = self._next_agent_id
            self._next_agent_id += 1

            # Create agent with slight variation
            seed_i = self.cfg.seed + i * 1000
            agent = RuleAgent(seed=seed_i)

            network = None
            if base_network is not None and HAS_TORCH:
                network = copy.deepcopy(base_network)
                self._mutate_weights(network, sigma=self.cfg.mutation_sigma * 0.1)

            # Jitter hyperparameters
            lr = self.cfg.mutation_sigma  # base LR; will be adjusted
            lr = 1e-6 * (1.0 + self.rng.gauss(0, 0.1))  # small jitter
            entropy = 0.001 * (1.0 + self.rng.gauss(0, 0.1))

            slot = AgentSlot(
                agent_id=agent_id,
                agent=agent,
                network=network,
                learning_rate=max(lr, 1e-8),
                entropy_coeff=max(entropy, 1e-5),
                generation=0,
            )
            self.population.append(slot)
            self.elo.register(agent_id)

        logger.info("Population initialized: %d agents.", len(self.population))

    # -----------------------------------------------------------------
    # Round-robin evaluation
    # -----------------------------------------------------------------

    def round_robin(self, num_deals: int | None = None) -> dict[int, float]:
        """Run a round-robin tournament and return Elo ratings.

        Each pair of agents plays ``num_deals`` duplicate boards.
        Elo ratings are updated based on IMP results.

        Args:
            num_deals: Deals per match. Defaults to config value.

        Returns:
            dict mapping agent_id -> Elo rating.
        """
        if num_deals is None:
            num_deals = self.cfg.round_robin_deals

        n = len(self.population)
        deals = self._generate_deals(num_deals)

        logger.info("Round-robin: %d agents, %d deals per match.", n, num_deals)

        results: dict[tuple[int, int], DuplicateResult] = {}

        for i in range(n):
            for j in range(i + 1, n):
                slot_a = self.population[i]
                slot_b = self.population[j]

                dup_result = self._duplicate.run(
                    deals, slot_a.agent, slot_b.agent
                )
                results[(slot_a.agent_id, slot_b.agent_id)] = dup_result

                # Update Elo
                if dup_result.total_imps_a > 0:
                    self.elo.update(slot_a.agent_id, slot_b.agent_id)
                elif dup_result.total_imps_a < 0:
                    self.elo.update(slot_b.agent_id, slot_a.agent_id)
                else:
                    self.elo.update(slot_a.agent_id, slot_b.agent_id, drawn=True)

        ratings = {
            slot.agent_id: self.elo.get_rating(slot.agent_id)
            for slot in self.population
        }

        logger.info("Round-robin complete. Top: %s", self.elo.get_rankings()[:3])
        return ratings

    # -----------------------------------------------------------------
    # Evolution
    # -----------------------------------------------------------------

    def evolve(self) -> None:
        """Replace bottom agents with mutated copies of top agents.

        The bottom ``replace_fraction`` agents are removed.  Each is
        replaced with a mutated copy of a top agent (sampled proportionally
        to rank).
        """
        n = len(self.population)
        num_replace = max(1, int(n * self.cfg.replace_fraction))

        # Sort by Elo (descending)
        ranked = sorted(
            self.population,
            key=lambda s: self.elo.get_rating(s.agent_id),
            reverse=True,
        )

        top_agents = ranked[:n - num_replace]
        bottom_agents = ranked[n - num_replace:]

        logger.info(
            "Evolution: replacing %d agents (bottom Elo: %s).",
            num_replace,
            [f"{s.agent_id}={self.elo.get_rating(s.agent_id):.0f}" for s in bottom_agents],
        )

        # Remove bottom agents from Elo tracker
        for slot in bottom_agents:
            self.elo.remove_agent(slot.agent_id)

        # Replace bottom with mutated copies of top
        new_slots: list[AgentSlot] = list(top_agents)

        for i in range(num_replace):
            parent = self.rng.choice(top_agents[:max(1, len(top_agents) // 2)])
            child = self._create_child(parent)
            new_slots.append(child)

        self.population = new_slots

    def _create_child(self, parent: AgentSlot) -> AgentSlot:
        """Create a mutated child from a parent agent."""
        child_id = self._next_agent_id
        self._next_agent_id += 1

        # Copy agent
        child_seed = self.rng.randint(0, 2**31)
        child_agent = RuleAgent(seed=child_seed)

        # Mutate network weights if available
        child_network = None
        if parent.network is not None and HAS_TORCH:
            child_network = copy.deepcopy(parent.network)
            self._mutate_weights(child_network, sigma=self.cfg.mutation_sigma)

        # Jitter hyperparameters
        lr_factor = 1.0 + self.rng.gauss(0, self.cfg.mutation_lr_jitter)
        lr = parent.learning_rate * max(lr_factor, 0.1)

        ent_factor = 1.0 + self.rng.gauss(0, self.cfg.mutation_entropy_jitter)
        entropy = parent.entropy_coeff * max(ent_factor, 0.1)

        child = AgentSlot(
            agent_id=child_id,
            agent=child_agent,
            network=child_network,
            learning_rate=max(lr, 1e-8),
            entropy_coeff=max(entropy, 1e-6),
            generation=parent.generation + 1,
            parent_id=parent.agent_id,
        )

        # Register with Elo (inherit parent's rating minus a penalty)
        parent_elo = self.elo.get_rating(parent.agent_id)
        self.elo.register(child_id, rating=parent_elo - 50)

        logger.debug(
            "Created child %d from parent %d (gen %d, lr=%.1e).",
            child_id, parent.agent_id, child.generation, child.learning_rate,
        )

        return child

    # -----------------------------------------------------------------
    # Training step
    # -----------------------------------------------------------------

    def train_step(self, agent_idx: int) -> dict[str, float]:
        """Run one PPO training step for a specific agent.

        The agent plays self-play deals, collects experience, and updates
        its policy.  If no neural network is available (rule-based agent),
        this is a no-op.

        Args:
            agent_idx: Index into the population list.

        Returns:
            Training metrics dict (empty if no-op).
        """
        slot = self.population[agent_idx]

        if slot.network is None or not HAS_TORCH:
            return {}

        # Import PPO trainer
        from bridgezero.training.ppo import PPO, PPOConfig
        from bridgezero.training.buffer import RolloutBuffer

        ppo_config = PPOConfig(
            learning_rate=slot.learning_rate,
            entropy_coeff=slot.entropy_coeff,
        )
        ppo = PPO(config=ppo_config)

        # Generate self-play experience
        buffer = RolloutBuffer()
        deals = self._generate_deals(self.cfg.envs_per_agent)

        agents = {d: slot.agent for d in Direction}
        for deal in deals:
            slot.agent.reset()
            game = Game(deal)

            try:
                result = game.run_with_agents(agents, agents)
                # Store terminal reward
                reward = result.normalized_reward_ns
                buffer.add(
                    obs=np.zeros(1, dtype=np.float32),  # placeholder
                    action=0,
                    log_prob=0.0,
                    value=0.0,
                    reward=reward,
                    done=True,
                )
            except Exception:
                continue

        if buffer.size == 0:
            return {}

        buffer.compute_returns_and_advantages()
        metrics = ppo.update(buffer, slot.network, batch_size=min(64, buffer.size))
        self._global_step += 1

        return metrics

    # -----------------------------------------------------------------
    # Full training loop
    # -----------------------------------------------------------------

    def run(self, num_rounds: int | None = None) -> None:
        """Run the full population training loop.

        For each round:
          1. Round-robin evaluation.
          2. Evolve: replace bottom agents.
          3. Each agent does PPO training steps.
          4. Checkpoint periodically.

        Args:
            num_rounds: Number of rounds. Defaults to config value.
        """
        if num_rounds is None:
            num_rounds = self.cfg.total_rounds

        logger.info(
            "Starting population training: %d rounds, %d agents.",
            num_rounds, len(self.population),
        )

        for round_num in range(1, num_rounds + 1):
            self._round = round_num
            logger.info("=== Round %d/%d ===", round_num, num_rounds)

            # 1. Evaluate
            ratings = self.round_robin()

            # 2. Evolve
            if round_num > 1:  # skip first round
                self.evolve()

            # 3. Train each agent
            for idx in range(len(self.population)):
                for _ in range(self.cfg.ppo_steps_per_round):
                    self.train_step(idx)

            # 4. Checkpoint
            if round_num % self.cfg.checkpoint_interval == 0:
                self._save_checkpoint(round_num)

            # Log
            rankings = self.elo.get_rankings()
            logger.info(
                "Round %d complete. Top Elo: %s",
                round_num,
                [(aid, f"{elo:.0f}") for aid, elo in rankings[:3]],
            )

        logger.info("Population training complete after %d rounds.", num_rounds)

    # -----------------------------------------------------------------
    # Checkpointing
    # -----------------------------------------------------------------

    def _save_checkpoint(self, round_num: int) -> None:
        """Save population state to disk."""
        ckpt_dir = Path(self.cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        state = {
            "round": round_num,
            "global_step": self._global_step,
            "elo_ratings": self.elo.get_rankings(),
            "population_size": len(self.population),
            "agent_info": [
                {
                    "agent_id": s.agent_id,
                    "generation": s.generation,
                    "parent_id": s.parent_id,
                    "learning_rate": s.learning_rate,
                    "entropy_coeff": s.entropy_coeff,
                    "elo": self.elo.get_rating(s.agent_id),
                }
                for s in self.population
            ],
        }

        # Save metadata
        import json
        meta_path = ckpt_dir / f"round_{round_num:04d}_meta.json"
        with open(meta_path, "w") as f:
            json.dump(state, f, indent=2)

        # Save neural network weights
        if HAS_TORCH:
            for slot in self.population:
                if slot.network is not None:
                    net_path = ckpt_dir / f"round_{round_num:04d}_agent_{slot.agent_id}.pt"
                    torch.save(slot.network.state_dict(), net_path)

        logger.info("Checkpoint saved: round %d -> %s", round_num, ckpt_dir)

    # -----------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------

    def _generate_deals(self, n: int) -> list[Deal]:
        """Generate deals using the curriculum scheduler."""
        step = self._global_step
        return self.curriculum.generate_deals(step, n)

    @staticmethod
    def _mutate_weights(network: nn.Module, sigma: float) -> None:
        """Add Gaussian noise to network parameters."""
        if not HAS_TORCH:
            return
        with torch.no_grad():
            for param in network.parameters():
                noise = torch.randn_like(param) * sigma
                param.add_(noise)

    # -----------------------------------------------------------------
    # Queries
    # -----------------------------------------------------------------

    def get_best_agent(self) -> AgentSlot:
        """Return the agent with the highest Elo."""
        return max(
            self.population,
            key=lambda s: self.elo.get_rating(s.agent_id),
        )

    def summary(self) -> str:
        """Formatted summary of the population."""
        lines = [
            "=" * 60,
            f"  Population: {len(self.population)} agents, round {self._round}",
            "=" * 60,
            self.elo.summary(),
            "",
            f"  Global training step: {self._global_step}",
            f"  Curriculum: {self.curriculum.summary(self._global_step)}",
            "=" * 60,
        ]
        return "\n".join(lines)
