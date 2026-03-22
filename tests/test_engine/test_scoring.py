"""Tests for bridge scoring."""

import pytest
from bridgezero.engine.types import Contract, Direction, DoubledState, Strain, Vulnerability
from bridgezero.engine.scoring import score_contract, score_to_imps, normalize_score, matchpoint_percentage


class TestScoring:
    # --- Making contracts ---

    def test_1nt_making(self):
        c = Contract(1, Strain.NOTRUMP, Direction.NORTH)
        assert score_contract(c, 7, Vulnerability.NONE) == 90  # 40 trick + 50 partscore

    def test_3nt_making_nv(self):
        c = Contract(3, Strain.NOTRUMP, Direction.NORTH)
        assert score_contract(c, 9, Vulnerability.NONE) == 400  # 100 trick + 300 game

    def test_3nt_making_vul(self):
        c = Contract(3, Strain.NOTRUMP, Direction.NORTH)
        assert score_contract(c, 9, Vulnerability.BOTH) == 600  # 100 trick + 500 game

    def test_4h_making_vul(self):
        c = Contract(4, Strain.HEARTS, Direction.SOUTH)
        assert score_contract(c, 10, Vulnerability.BOTH) == 620

    def test_4s_making_nv(self):
        c = Contract(4, Strain.SPADES, Direction.EAST)
        assert score_contract(c, 10, Vulnerability.NONE) == 420

    def test_5c_making(self):
        c = Contract(5, Strain.CLUBS, Direction.NORTH)
        assert score_contract(c, 11, Vulnerability.NONE) == 400  # 100 + 300

    def test_3nt_plus_one(self):
        c = Contract(3, Strain.NOTRUMP, Direction.NORTH)
        assert score_contract(c, 10, Vulnerability.NONE) == 430

    # --- Overtricks ---

    def test_overtricks_undoubled_major(self):
        c = Contract(4, Strain.HEARTS, Direction.NORTH)
        s_exact = score_contract(c, 10, Vulnerability.NONE)
        s_plus1 = score_contract(c, 11, Vulnerability.NONE)
        assert s_plus1 - s_exact == 30  # 30 per overtrick in major

    def test_overtricks_doubled_nv(self):
        c = Contract(2, Strain.HEARTS, Direction.NORTH, DoubledState.DOUBLED)
        s_exact = score_contract(c, 8, Vulnerability.NONE)
        s_plus1 = score_contract(c, 9, Vulnerability.NONE)
        assert s_plus1 - s_exact == 100  # 100 per doubled overtrick NV

    def test_overtricks_doubled_vul(self):
        c = Contract(2, Strain.HEARTS, Direction.NORTH, DoubledState.DOUBLED)
        s_exact = score_contract(c, 8, Vulnerability.BOTH)
        s_plus1 = score_contract(c, 9, Vulnerability.BOTH)
        assert s_plus1 - s_exact == 200  # 200 per doubled overtrick V

    # --- Slam bonuses ---

    def test_small_slam_nv(self):
        c = Contract(6, Strain.NOTRUMP, Direction.NORTH)
        s = score_contract(c, 12, Vulnerability.NONE)
        assert s == 990  # 190 trick + 300 game + 500 small slam

    def test_small_slam_vul(self):
        c = Contract(6, Strain.NOTRUMP, Direction.NORTH)
        s = score_contract(c, 12, Vulnerability.BOTH)
        assert s == 1440  # 190 trick + 500 game + 750 slam

    def test_grand_slam_nv(self):
        c = Contract(7, Strain.NOTRUMP, Direction.NORTH)
        s = score_contract(c, 13, Vulnerability.NONE)
        assert s == 1520  # 220 trick + 300 game + 1000 grand slam

    def test_grand_slam_vul(self):
        c = Contract(7, Strain.NOTRUMP, Direction.NORTH)
        s = score_contract(c, 13, Vulnerability.BOTH)
        assert s == 2220  # 220 trick + 500 game + 1500 grand slam

    # --- Undertricks ---

    def test_down_1_nv(self):
        c = Contract(4, Strain.SPADES, Direction.NORTH)
        assert score_contract(c, 9, Vulnerability.NONE) == -50

    def test_down_1_vul(self):
        c = Contract(4, Strain.SPADES, Direction.NORTH)
        assert score_contract(c, 9, Vulnerability.BOTH) == -100

    def test_down_2_doubled_nv(self):
        c = Contract(3, Strain.NOTRUMP, Direction.EAST, DoubledState.DOUBLED)
        assert score_contract(c, 7, Vulnerability.NONE) == -300

    def test_down_3_doubled_nv(self):
        c = Contract(3, Strain.NOTRUMP, Direction.EAST, DoubledState.DOUBLED)
        assert score_contract(c, 6, Vulnerability.NONE) == -500

    def test_down_1_doubled_vul(self):
        c = Contract(4, Strain.HEARTS, Direction.NORTH, DoubledState.DOUBLED)
        assert score_contract(c, 9, Vulnerability.BOTH) == -200

    def test_down_2_doubled_vul(self):
        c = Contract(4, Strain.HEARTS, Direction.NORTH, DoubledState.DOUBLED)
        assert score_contract(c, 8, Vulnerability.BOTH) == -500

    # --- Insult bonus ---

    def test_doubled_making_insult(self):
        c = Contract(2, Strain.SPADES, Direction.NORTH, DoubledState.DOUBLED)
        s = score_contract(c, 8, Vulnerability.NONE)
        # 60*2=120 trick -> game bonus 300, + 50 insult = 470
        assert s == 470

    def test_redoubled_making_insult(self):
        c = Contract(1, Strain.NOTRUMP, Direction.NORTH, DoubledState.REDOUBLED)
        s = score_contract(c, 7, Vulnerability.NONE)
        # 40*4=160 trick -> game bonus 300, + 100 insult = 560
        assert s == 560


class TestIMPs:
    def test_zero_diff(self):
        assert score_to_imps(0) == 0

    def test_small_diff(self):
        assert score_to_imps(10) == 0  # < 20
        assert score_to_imps(30) == 1  # 20-50

    def test_sign(self):
        assert score_to_imps(100) > 0
        assert score_to_imps(-100) < 0
        assert score_to_imps(100) == -score_to_imps(-100)

    def test_known_values(self):
        assert score_to_imps(400) == 9   # 370-430
        assert score_to_imps(800) == 13  # 750-900


class TestNormalize:
    def test_range(self):
        assert -1 <= normalize_score(-7600) <= 1
        assert -1 <= normalize_score(0) <= 1
        assert -1 <= normalize_score(7600) <= 1

    def test_zero(self):
        assert normalize_score(0) == 0.0


class TestMatchpoint:
    def test_basic(self):
        assert matchpoint_percentage(100, [50, 100, 150]) == 0.5

    def test_best(self):
        assert matchpoint_percentage(200, [50, 100, 150]) == 1.0

    def test_worst(self):
        assert matchpoint_percentage(0, [50, 100, 150]) == 0.0
