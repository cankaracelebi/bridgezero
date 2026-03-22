"""Tests for the game orchestrator and play state."""

import random
import pytest
from bridgezero.engine import *
from bridgezero.agents import RandomAgent, RuleAgent


class TestPlayState:
    def _make_play_state(self, seed=42):
        deal = deal_random(rng=random.Random(seed))
        contract = Contract(2, Strain.HEARTS, Direction.NORTH)
        return PlayState(contract=contract, hands=deal.hands), deal

    def test_opening_leader(self):
        ps, _ = self._make_play_state()
        assert ps.current_player == Direction.EAST  # LHO of North

    def test_follow_suit_required(self):
        ps, deal = self._make_play_state()
        leader = ps.current_player
        hand = ps.hands[leader]
        # Find a suit the leader has
        for suit in Suit:
            if hand.suit_length(suit) > 0:
                lead_suit = suit
                break
        # Lead a card in that suit
        lead_card = hand.cards_in_suit(lead_suit)[0]
        ps.play_card(lead_card)
        # Next player must follow suit if they can
        next_player = ps.current_player
        next_hand = ps.hands[next_player]
        legal = ps.legal_cards()
        if next_hand.suit_length(lead_suit) > 0:
            assert all(c.suit == lead_suit for c in legal)

    def test_any_card_when_void(self):
        """When void in led suit, any card is legal."""
        # This is tested implicitly by random play completing without errors
        ps, _ = self._make_play_state()
        rng = random.Random(99)
        for _ in range(52):
            if ps.is_complete:
                break
            ps.play_card(rng.choice(ps.legal_cards()))
        assert ps.is_complete
        assert ps.ns_tricks_won + ps.ew_tricks_won == 13

    def test_hands_not_mutated(self):
        deal = deal_random(rng=random.Random(42))
        original_lens = {d: len(deal.hands[d]) for d in Direction}
        contract = Contract(1, Strain.NOTRUMP, Direction.NORTH)
        ps = PlayState(contract=contract, hands=deal.hands)
        # Play some cards
        rng = random.Random(0)
        for _ in range(20):
            if ps.is_complete:
                break
            ps.play_card(rng.choice(ps.legal_cards()))
        # Original deal hands should be unchanged
        for d in Direction:
            assert len(deal.hands[d]) == original_lens[d]

    def test_visible_cards_declarer(self):
        ps, _ = self._make_play_state()
        visible = ps.visible_cards(Direction.NORTH)  # declarer
        assert visible[Direction.NORTH] is not None  # own hand
        assert visible[Direction.SOUTH] is not None  # dummy
        assert visible[Direction.EAST] is None
        assert visible[Direction.WEST] is None

    def test_visible_cards_defender(self):
        ps, _ = self._make_play_state()
        visible = ps.visible_cards(Direction.EAST)  # defender
        assert visible[Direction.EAST] is not None  # own hand
        assert visible[Direction.SOUTH] is not None  # dummy
        assert visible[Direction.NORTH] is None  # declarer hidden
        assert visible[Direction.WEST] is None  # partner hidden


class TestGame:
    def test_full_game_random(self):
        deal = deal_random(rng=random.Random(42))
        game = Game(deal)
        agents = {d: RandomAgent(seed=d) for d in Direction}
        result = game.run_with_agents(agents, agents)
        assert result.contract is not None or result.is_passed_out
        if not result.is_passed_out:
            assert 0 <= result.declarer_tricks <= 13

    def test_passed_out_game(self):
        deal = deal_random(rng=random.Random(42))
        game = Game(deal)
        for _ in range(4):
            game.make_call(PASS)
        assert game.phase == GamePhase.COMPLETE
        result = game.result()
        assert result.is_passed_out
        assert result.ns_score == 0

    def test_phase_transitions(self):
        deal = deal_random(rng=random.Random(42))
        game = Game(deal)
        assert game.phase == GamePhase.BIDDING
        game.make_call(Call.make_bid(1, Strain.CLUBS))
        game.make_call(PASS)
        game.make_call(PASS)
        game.make_call(PASS)
        assert game.phase == GamePhase.PLAYING
        rng = random.Random(0)
        while game.phase == GamePhase.PLAYING:
            game.play_card(rng.choice(game.play_state.legal_cards()))
        assert game.phase == GamePhase.COMPLETE

    def test_rule_vs_random_positive(self):
        """Rule agent should beat random over many deals."""
        total = 0
        n = 50
        for i in range(n):
            deal = deal_random(rng=random.Random(i))
            game = Game(deal)
            agents = {
                Direction.NORTH: RuleAgent(seed=i),
                Direction.SOUTH: RuleAgent(seed=i + 100),
                Direction.EAST: RandomAgent(seed=i + 200),
                Direction.WEST: RandomAgent(seed=i + 300),
            }
            result = game.run_with_agents(agents, agents)
            total += result.ns_score
        assert total > 0, f"Rule agent should beat random, got total NS={total}"

    def test_ns_score_perspective(self):
        """NS score should be positive when NS declares and makes, negative when down."""
        deal = deal_random(rng=random.Random(42))
        game = Game(deal)
        # North opens, NS declares
        game.make_call(Call.make_bid(7, Strain.NOTRUMP))
        game.make_call(PASS)
        game.make_call(PASS)
        game.make_call(PASS)
        rng = random.Random(0)
        while game.phase == GamePhase.PLAYING:
            game.play_card(rng.choice(game.play_state.legal_cards()))
        result = game.result()
        assert result.contract.declarer.pair == Pair.NS
        # 7NT is extremely unlikely to make with random play
        if result.declarer_tricks < 13:
            assert result.ns_score < 0  # down = negative for NS
