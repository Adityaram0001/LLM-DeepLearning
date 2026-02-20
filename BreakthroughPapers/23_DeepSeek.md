# DeepSeek-V2 & DeepSeek-R1: Efficient MoE & Reasoning (2024-2025)

**Authors:** DeepSeek-AI

**Institution:** DeepSeek

**Paper Links:**
- DeepSeek-V2: https://arxiv.org/abs/2405.04434
- DeepSeek-R1: https://arxiv.org/abs/2501.12948

**The Efficiency + Reasoning Papers:** DeepSeek introduced Multi-head Latent Attention (MLA) for extreme KV-cache compression, and later DeepSeek-R1 demonstrated that pure RL can teach LLMs to reason without any supervised fine-tuning on reasoning data.

---

## DeepSeek-V2: Architecture Innovation

### Multi-head Latent Attention (MLA)

```
Standard MHA KV-cache per token:
  n_heads × 2 × d_head = 128 × 2 × 128 = 32 KB

GQA (8 groups) KV-cache:
  8 × 2 × 128 = 2 KB

MLA KV-cache:
  Compress KV into low-rank latent vector
  d_latent = 512 → only 1 KB per token!

How MLA works:
K, V = W_KV · c_t         (compressed representation → KV)
c_t = W_compress · h_t     (hidden state → compressed, d_latent << d_model)

Store only c_t (tiny!) instead of full K, V
Reconstruct K, V on-the-fly during attention
```

### DeepSeekMoE Architecture

```
236B total parameters, 21B activated per token

128 "routed" experts + 2 "shared" experts
Top-6 routing: each token uses 6 of 128 experts + 2 shared

Shared experts: Always active, handle common patterns
Routed experts: Specialize in different knowledge/skills

Fine-grained experts: Each expert is 1/4 the size of standard experts
→ More experts, more specialization, better load balancing
```

---

## DeepSeek-R1: Reasoning Through RL

### Core Innovation

```
Conventional approach to reasoning:
1. Collect CoT reasoning examples (expensive, human-written)
2. SFT on reasoning examples
3. Maybe RLHF on top

DeepSeek-R1 approach:
1. Start with base model
2. Apply PURE reinforcement learning (GRPO)
3. Model discovers reasoning strategies ON ITS OWN
4. No supervised reasoning data needed!
```

### Group Relative Policy Optimization (GRPO)

```
For each prompt x:
1. Sample G responses: {y₁, ..., y_G} ~ π_θ(·|x)
2. Score each response: rᵢ = reward(x, yᵢ)
3. Compute advantages relative to group:
   Â_i = (r_i - mean(r)) / std(r)
4. Update policy:
   L_GRPO = -E[min(ratio × Â, clip(ratio, 1±ε) × Â)] - β·KL

No value model needed! Advantages computed within the group
Simpler and cheaper than PPO
```

### Emergent Reasoning Behaviors

```
With pure RL, the model spontaneously develops:
1. Chain-of-Thought reasoning (step-by-step)
2. Self-reflection ("Wait, let me reconsider...")
3. Self-verification ("Let me check: 5 + 3 = 8 ✓")
4. Backtracking ("That approach doesn't work, try another")

These emerged WITHOUT any human-written reasoning examples!
The reward signal alone taught the model to reason
```

---

## Results

### DeepSeek-V2

```
DeepSeek-V2 (236B total, 21B active):
- MMLU: 78.5%
- Matches LLaMA-3 70B on most benchmarks
- 5-10× cheaper inference than 70B dense model
- 42.5× smaller KV-cache than MHA equivalent
```

### DeepSeek-R1

```
Benchmark comparison:
                    GPT-4o    o1      DeepSeek-R1
AIME 2024 (math)    9.3%     79.2%    79.8%
MATH-500            74.6%    96.4%    97.3%
Codeforces ELO      1200     1891     2029
MMLU                88.7%    91.8%    90.8%

DeepSeek-R1 matches OpenAI o1 at fraction of the cost!
And it's open-source!
```

---

## 15-Point Quick Summary

1. **Multi-head Latent Attention (MLA)** — compresses KV-cache 42.5×
2. **236B total, 21B active** — massive capacity, efficient compute
3. **128 fine-grained routed experts + 2 shared experts** per layer
4. **Top-6 routing** for each token
5. **DeepSeek-R1: Pure RL teaches reasoning** — no supervised CoT data
6. **GRPO optimizer** — simpler than PPO, no value model
7. **Emergent reasoning behaviors** — self-reflection, verification, backtracking
8. **Matches OpenAI o1** on AIME (79.8% vs 79.2%) and MATH (97.3%)
9. **Open-source** — weights freely available
10. **5-10× cheaper** than equivalent dense models
11. **Distillation** — reasoning ability transferred to smaller models (1.5B-70B)
12. **R1-Zero** — showed reasoning emerges from RL alone (no SFT)
13. **2029 Codeforces ELO** — competitive with top human programmers
14. **Challenged industry assumption** that reasoning requires expensive data
15. **Most cost-efficient frontier model** as of early 2025
