# **Reinforcement Learning for Chess — Research Summary**

## **1. Giraffe (2015)**

[**Giraffe: Using Deep Reinforcement Learning to Play Chess**](https://arxiv.org/abs/1509.01549) — Matthew Lai

**Objective:** Learn a chess evaluation function through reinforcement learning with minimal handcrafted knowledge.

- **State representation:** 363 handcrafted features describing pieces, squares, mobility and interactions.
- **Value network:** MLP predicting the quality of a position.
- **Move network:** MLP trained through supervised learning on search-generated decisions.
- **Initialization:** Pretraining on material balance.
- **Search:** Minimax, alpha-beta pruning, quiescence search and probability-limited search.
- **RL:** TD-Leaf(λ = 0.7), learning from temporal differences between principal variation leaves.
- **Exploration:** Diverse starting positions and short self-play trajectories.

**Main takeaway:** Learning does not require completing entire games. A learned evaluation function combined with search can discover complex chess strategies.

## **2. AlphaZero (2018)**

[**A General Reinforcement Learning Algorithm That Masters Chess, Shogi, and Go Through Self-Play**](https://doi.org/10.1126/science.aar6404) — Silver et al.

**Objective:** Achieve superhuman performance through self-play without human knowledge beyond game rules.

- **State representation:** 119 × 8 × 8 tensor, including eight historical positions.
- **Architecture:** Residual CNN with shared backbone, policy head and value head.
- **Initialization:** Random weights.
- **Search:** MCTS guided by PUCT, replacing random rollouts with neural network evaluations.
- **Policy target:** Normalized MCTS visit counts.
- **Value target:** Final game outcome (−1, 0, +1).
- **Exploration:** Dirichlet noise and temperature-based move sampling.
- **Training:** Replay buffer, policy cross-entropy, value MSE and L2 regularization.

**Main takeaway:** The network improves search, and search improves the network. Extremely effective, but computationally expensive.

## **3. Gumbel AlphaZero (2022)**

[**Policy Improvement by Planning with Gumbel**](https://openreview.net/pdf?id=bERaNdoegnO) — Danihelka et al.

**Objective:** Improve AlphaZero's learning efficiency with fewer search simulations.

- **Gumbel-Top-k:** Sample distinct promising actions without replacement.
- **Sequential Halving:** Progressively eliminate weaker moves and allocate simulations to surviving candidates.
- **Completed Q-values:** Estimate unvisited action values rather than assigning them zero probability.
- **Improved policy:** Combine original logits with transformed Q-values.
- **Policy loss:** KL divergence between the improved policy and the network policy.
- **Full Gumbel:** Replace PUCT inside the tree with deterministic policy-based selection.
- **Architecture optimization:** Bottleneck residual blocks and global broadcasting.

**Main takeaway:** Improve the information extracted from each simulation rather than increasing the number of simulations.

## **4. Searchless Chess (2026)**

[**Beyond Search-Imitation: Prior-Directed Exploration for Searchless Chess**](https://arxiv.org/abs/2608.27757) — Miłosz et al.

**Objective:** Improve a pretrained chess network without tree search during fine-tuning or gameplay.

- **Architecture:** Pretrained transformer with policy and WDL (Win/Draw/Loss) heads.
- **Three networks:** Frozen reference, online network and EMA target network.
- **RL:** TD(0) actor-critic, allowing updates before game termination.
- **Prior-directed exploration:** Forward KL divergence toward the pretrained policy to preserve existing knowledge.
- **Adaptive temperature:** Exploration proportional to WDL prediction entropy.
- **Importance sampling:** Correct the difference between behaviour and target policies.
- **Loss:** Policy gradient + KL regularization + WDL cross-entropy.

**Main takeaway:** Searchless RL can improve an already competent network at relatively low computational cost. Tactical accuracy improvements do not necessarily translate into higher Elo.

## **5. Efficient Self-Play Chess (2026)**

[**Engineering Efficient Self-Play Chess: Search, Replay, and Throughput Under Limited Compute**](https://arxiv.org/abs/2609.37447) — Bertil Braun

**Objective:** Optimize the entire AlphaZero training pipeline under computational constraints.

**Search optimizations**

- Progressive simulation budget.
- Tree reuse with visit decay.
- First-play urgency (FPU).
- Forced playouts and policy target pruning.

**Data optimizations**

- Diversified starting positions and targeted restarts.
- Policy-surprise prioritized replay using KL divergence.
- Progressive replay buffer sizing.
- Statistically calibrated resignation.
- Soft WDL targets for truncated games.

**Architecture optimizations**

- Compact 52 × 8 × 8 input representation.
- From-to policy head using query-key dot products.
- WDL value head.
- Auxiliary heads: next policy and remaining game length.
- Progressive network sizing.

**Computational optimizations**

- Batched inference across independent games.
- C++ search implementation.
- Asynchronous self-play and training.
- Quantization-aware training (INT8).
- ONNX, TensorRT and memory-mapped replay.

**Main takeaway:** Optimize the complete learning pipeline, not just individual components. Faster search is useless if it produces significantly worse training data.

## **Global comparison**

| Concept           | Giraffe           | AlphaZero    | Gumbel AZ         | Searchless      | Efficient Self-Play |
| ----------------- | ----------------- | ------------ | ----------------- | --------------- | ------------------- |
| Architecture      | MLPs              | ResNet       | ResNet            | Transformer     | ResNet              |
| Initialization    | Material          | Random       | Random            | Pretrained      | Random              |
| Search            | Minimax           | MCTS         | Gumbel MCTS       | None            | Optimized MCTS      |
| Value learning    | TD-Leaf(λ)        | Outcome      | Outcome           | TD(0)           | WDL                 |
| Policy learning   | Supervised        | Visit counts | Completed Q       | Policy gradient | Pruned visits       |
| Exploration       | Diverse states    | Dirichlet    | Gumbel            | Prior KL        | Targeted restarts   |
| Main contribution | Temporal learning | Self-play    | Search efficiency | Searchless RL   | System efficiency   |

## **Possible hybrid approach**

| Component              | Selected technique             | Source            |
| ---------------------- | ------------------------------ | ----------------- |
| Architecture           | Residual CNN + policy + WDL    | AlphaZero / Braun |
| Search                 | Gumbel MCTS                    | Gumbel AZ         |
| Search allocation      | Sequential Halving             | Gumbel AZ         |
| Policy targets         | Completed Q-values             | Gumbel AZ         |
| Starting positions     | Diversified and prioritized    | Giraffe / Braun   |
| Replay                 | Policy-surprise prioritization | Braun             |
| Inference              | Batching + tree reuse          | Braun             |
| Model scaling          | Progressive sizing             | Braun             |
| Fine-tuning            | TD(0) actor-critic             | Searchless        |
| Knowledge preservation | Forward KL + EMA               | Searchless        |

**Target metric:** maximize Elo improvement per hour of computation rather than simply maximizing Elo.