"""WBridge5 benchmark harness.

Benchmarks BridgeZero against WBridge5 (via BlueChip protocol) when
available, or falls back to a rule-based baseline agent for self-
contained benchmarking.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Sequence

from bridgezero.engine.types import Deal, Direction, Vulnerability
from bridgezero.engine.deck import deal_random
from bridgezero.agents.base import Agent
from bridgezero.agents.rule_agent import RuleAgent
from bridgezero.evaluation.duplicate import DuplicateMatch, DuplicateResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkResult:
    """Result of a benchmark run."""
    opponent_name: str
    num_deals: int
    duplicate_result: DuplicateResult
    using_wbridge5: bool

    @property
    def total_imps(self) -> int:
        return self.duplicate_result.total_imps_a

    @property
    def imps_per_deal(self) -> float:
        return self.duplicate_result.imps_per_deal

    @property
    def wins(self) -> int:
        return self.duplicate_result.wins_a

    @property
    def losses(self) -> int:
        return self.duplicate_result.wins_b

    @property
    def draws(self) -> int:
        return self.duplicate_result.draws

    def summary(self) -> str:
        mode = "WBridge5 (BlueChip)" if self.using_wbridge5 else "Rule-based baseline"
        lines = [
            "=" * 60,
            f"  WBridge5 Benchmark",
            "=" * 60,
            f"  Opponent:     {self.opponent_name} ({mode})",
            f"  Boards:       {self.num_deals}",
            f"  Total IMPs:   {self.total_imps:+d}",
            f"  IMPs/deal:    {self.imps_per_deal:+.2f}",
            f"  Wins/Losses/Draws: {self.wins}/{self.losses}/{self.draws}",
            "",
        ]

        # Verdict
        if self.imps_per_deal > 0.5:
            lines.append("  Verdict: BridgeZero WINS convincingly")
        elif self.imps_per_deal > 0:
            lines.append("  Verdict: BridgeZero leads (marginal)")
        elif self.imps_per_deal > -0.5:
            lines.append("  Verdict: Roughly even")
        else:
            lines.append("  Verdict: Opponent leads")

        lines.append("=" * 60)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# WBridge5Benchmark
# ---------------------------------------------------------------------------

class WBridge5Benchmark:
    """Benchmark against WBridge5 (or fallback to rule-based baseline).

    Attempts to use the WBridge5 agent via BlueChip protocol.  If WBridge5
    is not available (not installed, no TCP connection), gracefully falls
    back to the built-in RuleAgent as a baseline.

    Usage::

        bench = WBridge5Benchmark(seed=42)
        result = bench.run_benchmark(my_agent, num_deals=1000)
        print(result.summary())
    """

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self._duplicate = DuplicateMatch()

    def run_benchmark(
        self,
        agent: Agent,
        num_deals: int = 1000,
        *,
        wbridge5_host: str = "localhost",
        wbridge5_port: int = 2000,
    ) -> BenchmarkResult:
        """Run the benchmark.

        Tries to connect to WBridge5 first.  On failure, uses RuleAgent.

        Args:
            agent: The agent to benchmark.
            num_deals: Number of duplicate deals.
            wbridge5_host: Host for WBridge5 BlueChip protocol.
            wbridge5_port: Port for WBridge5 BlueChip protocol.

        Returns:
            BenchmarkResult with scores and details.
        """
        opponent, using_wbridge5, opponent_name = self._get_opponent(
            wbridge5_host, wbridge5_port
        )

        deals = self._generate_deals(num_deals)
        logger.info(
            "Running benchmark: %d deals vs %s (wbridge5=%s)",
            num_deals, opponent_name, using_wbridge5,
        )

        dup_result = self._duplicate.run(deals, agent, opponent)

        return BenchmarkResult(
            opponent_name=opponent_name,
            num_deals=num_deals,
            duplicate_result=dup_result,
            using_wbridge5=using_wbridge5,
        )

    def run_quick_benchmark(
        self,
        agent: Agent,
        num_deals: int = 100,
    ) -> BenchmarkResult:
        """Run a quick benchmark with fewer deals (for CI / smoke tests)."""
        return self.run_benchmark(agent, num_deals=num_deals)

    # -----------------------------------------------------------------
    # Internal
    # -----------------------------------------------------------------

    def _get_opponent(
        self,
        host: str,
        port: int,
    ) -> tuple[Agent, bool, str]:
        """Try to instantiate WBridge5 agent, fall back to RuleAgent."""
        try:
            from bridgezero.agents.wbridge5_agent import WBridge5Agent
            opponent = WBridge5Agent(host=host, port=port)
            # Test connection with a quick ping
            opponent.ping()
            logger.info("Connected to WBridge5 at %s:%d", host, port)
            return opponent, True, "WBridge5"
        except Exception as e:
            logger.info(
                "WBridge5 not available (%s). Falling back to rule-based baseline.", e
            )
            baseline = RuleAgent(seed=self.rng.randint(0, 2**31))
            return baseline, False, "RuleAgent (baseline)"

    def _generate_deals(self, n: int) -> list[Deal]:
        """Generate deals with standard rotation."""
        deals = []
        vul_cycle = [
            Vulnerability.NONE, Vulnerability.NS,
            Vulnerability.EW, Vulnerability.BOTH,
        ]
        for i in range(n):
            dealer = Direction(i % 4)
            vul = vul_cycle[i % 4]
            deals.append(deal_random(dealer=dealer, vulnerability=vul, rng=self.rng))
        return deals
