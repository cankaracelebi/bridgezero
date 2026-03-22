# BridgeZero Training Plan

## Overview

Three-phase training pipeline: Supervised → Self-Play RL → Population Training.
Each phase builds on the previous. The system can be checkpointed and resumed at any stage.

---

## Phase 1: Supervised Pre-Training

**Goal**: Bootstrap the bidding and card play networks from human expert data so self-play starts from a competent baseline instead of random.

### 1A: Data Preparation

**Bidding data**:
- Source: BBO (Bridge Base Online) game archives in PBN format, OpenSpiel SAYC dataset (1M training, 10K eval)
- Each sample: `(hand_52_binary, auction_history, vulnerability, dealer, expert_bid_index)`
- Convention labels derived from auction patterns (Stayman, Transfers, etc.) for probe supervision
- Target: 1M+ labeled bidding decisions

**Card play data**:
- Source: Same PBN archives + DDS-solved positions
- Precompute DDS tables for all deals: `generate_dds.py` → `data/dds_tables/`
- Each sample: `(visible_cards, play_history, contract, expert_card_index)`
- Trick estimator targets: `(full_deal_52, contract, remaining_cards, dds_tricks)`
- Target: 500K+ card play positions, 1M+ trick estimator positions

**Probe supervision data**:
- Derived from actual hands (no separate collection needed)
- For each bidding decision: extract ground truth HCP, suit lengths, balanced, void, singleton, etc.
- Convention labels: pattern-match auction sequences to known SAYC conventions

### 1B: Bidding Network Training

```
Model:     Transformer encoder (6-layer, dim=512, 8 heads)
           + Policy head (MLP 512→512→38)
           + Value head (MLP 512→512→1)
           + 60 concept probes (Linear/MLP, stop-gradient)

Optimizer: AdamW, lr=3e-4, weight_decay=0.01, warmup 1000 steps → cosine decay
Batch:     2048 (scale with VRAM)
Precision: BF16 mixed precision
Epochs:    40 over the full dataset

Losses:
  L_policy = CrossEntropy(π, expert_bid)              weight: 1.0
  L_value  = MSE(V, dds_normalized_score)              weight: 0.5
  L_probes = Σ CrossEntropy(probe_i, true_concept_i)   weight: 0.3 (separate optimizer)

Probes have their own AdamW optimizer (lr=1e-3) — they train faster since they're tiny.

Checkpoints: save every 5 epochs
Logging: W&B — track policy accuracy, value MSE, per-probe accuracy
```

**Milestone**: >60% agreement with expert bids. Average probe accuracy >85%. Value prediction within 0.05 of DDS-normalized score.

### 1C: Card Play Network Training

```
Models (trained separately):
  Declarer net:  MLP(play_obs_dim → 1024 → 1024 → 52) — outputs card logits
  Defense net:   MLP(play_obs_dim → 1024 → 1024 → 52) — outputs card logits
  Trick estimator: MLP(52*4 + 12 → 512 → 512 → 1) — predicts tricks from full deal

Optimizer: AdamW, lr=1e-3
Batch:     4096
Epochs:    20

Losses:
  Declarer/Defense: CrossEntropy(card_logits[legal_mask], expert_card)
  Trick estimator:  MSE(predicted_tricks, dds_tricks)  normalized by /13

Belief network (trained later in Phase 2, not needed for supervised):
  Input: visible_cards + play_history + auction_summary
  Output: P(card_i in hand_j) for each hidden card and hidden hand
  Architecture: 4-layer Transformer, dim=256
  Training: supervised on actual card locations, cross-entropy per card
```

**Milestone**: Card play within 0.5 tricks of DDS average. Trick estimator MSE < 0.3 tricks.

### 1D: Data Pipeline Implementation

```
Files to implement:
  bridgezero/training/data_loader.py    — PBN parsing, batching, train/val split
  bridgezero/training/supervised.py     — training loops for bidding and card play
  bridgezero/bidding/concepts.py        — concept definitions and ground truth extraction
  bridgezero/bidding/encoder.py         — hand + auction → tensor
  bridgezero/bidding/network.py         — Transformer + policy/value heads
  bridgezero/bidding/probes.py          — 60 concept probes
  bridgezero/cardplay/encoder.py        — play state → tensor
  bridgezero/cardplay/declarer_net.py   — declarer policy network
  bridgezero/cardplay/defense_net.py    — defense policy network
  bridgezero/cardplay/trick_estimator.py — neural DDS replacement
  scripts/train_bidding.py              — entry point
  scripts/train_cardplay.py             — entry point
  scripts/generate_dds.py               — precompute DDS tables
```

---

## Phase 2: Self-Play RL + Emergent Conventions

**Goal**: Improve beyond human imitation through self-play. Discover emergent conventions.

### 2A: Self-Play Infrastructure

```
Files to implement:
  bridgezero/training/ppo.py            — PPO with clip, GAE, entropy bonus
  bridgezero/training/self_play.py      — self-play game generation loop
  bridgezero/training/fictitious_play.py — FSP opponent checkpoint sampling
  bridgezero/training/reward.py         — phased reward (DDS→noisy DDS→actual play)
  bridgezero/training/buffer.py         — experience replay buffer
  bridgezero/training/stability.py      — grad norm monitor, checkpoint rollback, EMA
  bridgezero/training/probe_trainer.py  — async probe retraining
  bridgezero/training/oracle_coach.py   — hidden info coaching (Suphx-style)
```

### 2B: Self-Play Training Loop

```
Initialize:
  Load supervised checkpoint for all networks
  Create checkpoint store for FSP (add supervised checkpoint as first entry)

For step = 1 to 10000:

  ┌─ GENERATE GAMES ─────────────────────────────────────────┐
  │                                                           │
  │  Sample opponent checkpoint uniformly from store (FSP)    │
  │  Run 8192 parallel deals:                                 │
  │    Bidding: current policy π for NS, opponent π' for EW   │
  │    Card play: PIMC search (belief net + trick estimator)  │
  │    Score: IMP-normalized reward                           │
  │                                                           │
  │  Collect trajectories:                                    │
  │    For each bidding decision:                             │
  │      (obs, action, log_prob, value_est, reward)           │
  │    For each card play decision:                           │
  │      (obs, action, log_prob, value_est, reward)           │
  └───────────────────────────────────────────────────────────┘

  ┌─ PPO UPDATE ──────────────────────────────────────────────┐
  │                                                           │
  │  Compute advantages via GAE(λ=0.95, γ=1.0)               │
  │                                                           │
  │  For epoch = 1 to 10:                                     │
  │    For each minibatch (size 256):                         │
  │      ratio = π_new(a|s) / π_old(a|s)                     │
  │      L_clip = -min(ratio * A, clip(ratio,0.8,1.2) * A)   │
  │      L_value = MSE(V(s), returns)                         │
  │      L_entropy = -H(π_new)                                │
  │      L = L_clip + 1.0*L_value - 0.001*L_entropy           │
  │      Backprop, clip grad norm to 0.5                      │
  │                                                           │
  │  Learning rate: 1e-6 (much lower than supervised)         │
  └───────────────────────────────────────────────────────────┘

  ┌─ STABILITY CHECKS (every step) ──────────────────────────┐
  │                                                           │
  │  If grad_norm > 10x running_avg: halve LR for 50 steps   │
  │  If IMP_score drops >1.0 from best: rollback checkpoint   │
  │  Update EMA of policy weights (decay=0.999)               │
  └───────────────────────────────────────────────────────────┘

  ┌─ PROBE RETRAINING (every 200 steps) ─────────────────────┐
  │                                                           │
  │  Freeze encoder, retrain all 60 probes on:                │
  │    50% original supervised data                           │
  │    50% recent self-play data (we know true hands)         │
  │  Track probe accuracy on held-out set                     │
  │  If any probe drops >5%: trigger immediate retrain        │
  └───────────────────────────────────────────────────────────┘

  ┌─ CONVENTION MINING (every 500 steps) ────────────────────┐
  │                                                           │
  │  Collect last 50K bidding decisions:                      │
  │    (auction_prefix, bid, hand, latent_h, probe_preds)     │
  │                                                           │
  │  Group by (auction_prefix_hash, bid_action)               │
  │  For groups with >100 occurrences:                        │
  │    DBSCAN cluster on probe activations                    │
  │    For each cluster:                                      │
  │      Compute hand stats (HCP mean/std, suit lengths)      │
  │      Compute probe consistency (low intra-cluster var?)   │
  │      Compute partnership MI with partner's next bid       │
  │      Compute IMP utility vs alternative bids              │
  │      If MI > 0.3 AND utility > +0.1 IMP:                 │
  │        Bootstrap significance test (1000 resamples)       │
  │        If significant: register as emergent convention    │
  │                                                           │
  │  Prune stale emergent conventions (every 2000 steps)      │
  │  Log all conventions to W&B dashboard                     │
  └───────────────────────────────────────────────────────────┘

  ┌─ DRIFT DETECTION (every 100 steps) ──────────────────────┐
  │                                                           │
  │  Evaluate on 1000 known-answer SAYC hands                 │
  │  For each seeded convention:                              │
  │    When probe detects this convention,                    │
  │    does actual hand match SAYC constraints?               │
  │  Track KL divergence from supervised-phase distribution   │
  │  If KL > 0.5: alert + relabel drifted convention          │
  └───────────────────────────────────────────────────────────┘

  ┌─ CAUSAL VALIDATION (every 500 steps) ────────────────────┐
  │                                                           │
  │  For 200 test hands:                                      │
  │    For each probe:                                        │
  │      Perturb h along probe's weight direction             │
  │      Measure KL divergence of policy output               │
  │      If KL > threshold: probe is causally relevant        │
  │  Log causal scores per probe to W&B                       │
  └───────────────────────────────────────────────────────────┘

  ┌─ REWARD PHASING ─────────────────────────────────────────┐
  │                                                           │
  │  Steps 1-1000:     DDS score + Gaussian noise (σ=1 trick)│
  │  Steps 1000-3000:  Mix DDS (50%) + actual play (50%)      │
  │  Steps 3000+:      Actual play outcomes only              │
  │  All normalized:   reward = score / 7600                  │
  └───────────────────────────────────────────────────────────┘

  ┌─ CHECKPOINTING ──────────────────────────────────────────┐
  │                                                           │
  │  Save checkpoint every 100 steps                          │
  │  Add to FSP opponent store                                │
  │  Track best checkpoint by IMP vs rule-based baseline      │
  └───────────────────────────────────────────────────────────┘
```

### 2C: Card Play Search (PIMC)

```
Files to implement:
  bridgezero/cardplay/belief_net.py  — belief network (Transformer)
  bridgezero/cardplay/pimc.py        — world sampling from beliefs
  bridgezero/cardplay/search.py      — belief-state PIMC search

Search algorithm per card decision:
  1. belief_net(visible, play_history) → P(card_i in hand_j)
  2. Sample 100 consistent worlds from belief distribution
  3. For each legal card c (batch all worlds together for GPU efficiency):
     tricks[c] = mean([trick_estimator(world_k, c) for k in 1..100])
  4. Play argmax(tricks)

GPU optimization:
  - Batch all 100 worlds × all legal cards into one forward pass
  - trick_estimator sees (100 * num_legal) samples at once
  - Single GPU kernel, no Python loop over worlds
```

### 2D: Belief Network Training

```
Trained during early Phase 2 (steps 1-500) before full PIMC search:

Input:  visible_cards (52) + cards_played_sequence + auction_summary
Output: for each of 26 hidden cards, P(in_hand_left) and P(in_hand_right)
Loss:   Binary cross-entropy per card per position
Data:   Self-play deals where we know the true layout

Then frozen and used for PIMC sampling.
Retrained every 2000 steps on recent play data.
```

**Phase 2 Milestone**: >+2 IMPs/board vs rule-based. >+0.5 IMPs vs supervised-only. First emergent conventions discovered. Probe accuracy maintained >80%.

---

## Phase 3: Population Training + Convention Diversity

**Goal**: Robustness through diverse opponents. Study convention evolution.

### 3A: Population Setup

```
Files to implement:
  bridgezero/training/population.py   — population management
  bridgezero/training/curriculum.py   — progressive difficulty
  bridgezero/evaluation/evaluator.py  — round-robin evaluation
  bridgezero/evaluation/duplicate.py  — duplicate bridge format
  bridgezero/evaluation/elo_tracker.py — Elo ratings
  bridgezero/conventions/card_export.py — convention card generation

Population: 16 agents initialized from best Phase 2 checkpoint
Each agent has:
  - Own bidding network weights
  - Own convention registry (seeded + emergent)
  - Own Elo rating

Training loop:
  For round = 1 to 1000:
    Round-robin: each agent pair plays 100 duplicate deals
    Compute Elo ratings
    Bottom 4 agents: reinitialize from mutated copies of top 4
    Mutation: perturb weights (σ=0.01), jitter hyperparams (LR, entropy coeff)
    Each agent does 50 PPO steps of self-play
    Mine conventions per agent
    Export convention cards for analysis
```

### 3B: Convention Diversity Analysis

```
Files to implement:
  bridgezero/conventions/emergence.py      — emergent convention miner
  bridgezero/conventions/drift.py          — drift detection + relabeling
  bridgezero/conventions/coherence.py      — partnership coherence (MI)
  bridgezero/conventions/describer.py      — NL description generator
  bridgezero/evaluation/convention_eval.py — convention metrics
  bridgezero/evaluation/explainability_eval.py — explanation quality metrics

Analyses:
  - Which SAYC conventions survive across all populations?
  - Which emergent conventions appear independently in multiple populations?
  - Do populations develop incompatible convention systems?
  - Convention rediscovery test: does any population reinvent Stayman/Transfers?
  - Cross-partnership: can agent from population A play with agent from population B?
```

### 3C: WBridge5 Benchmark

```
Files to implement:
  bridgezero/agents/wbridge5_agent.py      — BlueChip protocol wrapper
  bridgezero/evaluation/wbridge5_bench.py  — benchmark harness

Setup:
  Use OpenSpiel's bluechip_bridge_wrapper.py for protocol
  Run 1000+ duplicate deals: BridgeZero NS vs WBridge5 EW, then swap
  Score by IMPs
  Fallback: benchmark vs open-source engines (Ben)
```

**Phase 3 Milestone**: Positive IMPs vs WBridge5. Emergent conventions with >80% partnership coherence. Convention cards exportable and human-readable.

---

## Evaluation Metrics (tracked throughout)

| Metric | Target | When |
|--------|--------|------|
| Expert bid agreement | >60% | Phase 1 |
| Probe accuracy (avg) | >85% | Phase 1, maintained in Phase 2 |
| Card play vs DDS | within 0.5 tricks | Phase 1 |
| Trick estimator MSE | <0.3 tricks | Phase 1 |
| IMP vs rule-based | >+2.0/deal | Phase 2 |
| IMP vs supervised-only | >+0.5/deal | Phase 2 |
| Explanation consistency | >85% | Phase 2 |
| Causal probe score | >70% probes causal | Phase 2 |
| Emergent convention count | >5 coherent | Phase 2 |
| IMP vs WBridge5 | positive | Phase 3 |
| Partnership coherence (emergent) | MI >0.3 | Phase 3 |
| Convention rediscovery | detect 3+ known conventions | Phase 3 |

---

## Hardware Requirements

| Phase | Min VRAM | Recommended | Wall Time (est.) |
|-------|----------|-------------|------------------|
| 1A: Data prep | CPU only | 32GB RAM | hours |
| 1B: Bidding supervised | 16GB | 24GB+ | 1-2 days |
| 1C: Card play supervised | 16GB | 24GB+ | 1 day |
| 2: Self-play (10K steps) | 24GB | 48GB+ | 5-10 days |
| 3: Population (16 agents) | 48GB+ | multi-GPU | 7-14 days |

Self-play is the bottleneck. Card play PIMC search dominates compute:
  8192 envs × 52 cards × 5 legal × 100 worlds = ~2B trick estimator calls per step

Key optimizations:
  - Batched inference: all worlds in one GPU kernel
  - torch.compile on trick estimator and belief net
  - Reduce PIMC samples: 100 → 30 with better belief net
  - Skip search in early self-play: use raw card play policy, enable search after step 2000

---

## Implementation Order

```
Phase 1 (implement in this order):
  1. bridgezero/training/data_loader.py
  2. bridgezero/bidding/concepts.py
  3. bridgezero/bidding/encoder.py
  4. bridgezero/bidding/network.py
  5. bridgezero/bidding/probes.py
  6. bridgezero/bidding/policy.py
  7. bridgezero/training/supervised.py
  8. bridgezero/cardplay/encoder.py (already exists as engine/state.py)
  9. bridgezero/cardplay/declarer_net.py
  10. bridgezero/cardplay/defense_net.py
  11. bridgezero/cardplay/trick_estimator.py
  12. scripts/generate_dds.py
  13. scripts/train_bidding.py
  14. scripts/train_cardplay.py

Phase 2 (implement in this order):
  15. bridgezero/training/buffer.py
  16. bridgezero/training/ppo.py
  17. bridgezero/training/reward.py
  18. bridgezero/training/fictitious_play.py
  19. bridgezero/training/stability.py
  20. bridgezero/training/self_play.py
  21. bridgezero/cardplay/belief_net.py
  22. bridgezero/cardplay/pimc.py
  23. bridgezero/cardplay/search.py
  24. bridgezero/training/probe_trainer.py
  25. bridgezero/training/oracle_coach.py
  26. bridgezero/conventions/convention.py
  27. bridgezero/conventions/registry.py
  28. bridgezero/conventions/sayc.py
  29. bridgezero/conventions/detector.py
  30. bridgezero/conventions/emergence.py
  31. bridgezero/conventions/coherence.py
  32. bridgezero/conventions/drift.py
  33. bridgezero/conventions/describer.py
  34. bridgezero/explain/probe_reader.py
  35. bridgezero/explain/templates.py
  36. bridgezero/explain/generator.py
  37. bridgezero/explain/confidence.py
  38. bridgezero/explain/causal_probe.py
  39. bridgezero/explain/alert_responder.py
  40. bridgezero/explain/consistency.py
  41. scripts/train_full.py

Phase 3 (implement in this order):
  42. bridgezero/training/population.py
  43. bridgezero/training/curriculum.py
  44. bridgezero/evaluation/evaluator.py
  45. bridgezero/evaluation/duplicate.py
  46. bridgezero/evaluation/elo_tracker.py
  47. bridgezero/evaluation/convention_eval.py
  48. bridgezero/evaluation/explainability_eval.py
  49. bridgezero/evaluation/wbridge5_bench.py
  50. bridgezero/agents/wbridge5_agent.py
  51. bridgezero/conventions/card_export.py
  52. bridgezero/conventions/alert.py
  53. scripts/evaluate.py
  54. scripts/play_interactive.py
  55. scripts/export_conventions.py
```
