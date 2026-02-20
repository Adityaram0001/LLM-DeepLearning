# Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer (MoE, 2017) & Mixtral of Experts (2024)

**Authors (Original):** Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, et al. (Google Brain, 2017)

**Authors (Mixtral):** Albert Jiang, Alexandre Sablayrolles, et al. (Mistral AI, 2024)

**Combined Coverage:** MoE fundamentals + modern application in Mixtral-8x7B.

---

## Core Innovation

Mixture of Experts (MoE) scales model capacity WITHOUT proportionally scaling compute. Only a subset of "expert" networks is activated for each input, giving huge models with sparse compute.

```
Dense model (7B): Every token activates ALL 7B parameters
MoE model (46.7B total, 8 experts): Each token activates only 2 experts (~12.9B params)

Same compute as ~13B model, but capacity of ~47B model!
```

---

## Mathematical Formulations

### 1. MoE Layer

```
Standard FFN: y = FFN(x)

MoE FFN: y = Σᵢ G(x)ᵢ · Eᵢ(x)

Where:
- Eᵢ: Expert network i (each is a standard FFN)
- G(x): Gating function that selects experts
- G(x)ᵢ: Weight for expert i (most are zero)
- N: Total number of experts
```

### 2. Gating (Router) Function

```
Sparse gating with Top-K:

G(x) = TopK(softmax(W_g · x))

Where:
- W_g ∈ ℝ^(N × d): learnable gating weights
- TopK: Keep only K largest values, set rest to 0
- K typically 1 or 2 (Mixtral uses K=2)

For Mixtral (K=2, N=8):
router_logits = W_g · x           # [8] scores
top2 = TopK(softmax(router_logits), k=2)  # Keep 2 experts
y = top2[0].weight * Expert_a(x) + top2[1].weight * Expert_b(x)
```

### 3. Load Balancing Loss

```
Problem: Without balancing, router may always pick same experts
Some experts get all tokens (overloaded)
Other experts get none (wasted parameters)

Auxiliary loss:
L_balance = α · N · Σᵢ fᵢ · pᵢ

Where:
- fᵢ: Fraction of tokens routed to expert i
- pᵢ: Mean routing probability for expert i
- α: Balancing coefficient (~0.01)
- N: Number of experts

This penalizes uneven distribution across experts
Encourages each expert to handle roughly equal tokens
```

---

## Mixtral-8x7B Architecture

```
Base: Mistral-7B architecture
Modification: Replace every FFN with MoE layer

Each MoE layer:
- 8 expert FFNs (each ~7B worth of FFN params)
- 1 router/gating network (small linear layer)
- Top-2 routing: each token goes to 2 experts

Total parameters: 46.7B (all experts)
Active parameters: ~12.9B per token (2 of 8 experts + attention)
```

| Aspect | Mistral-7B | Mixtral-8x7B |
|--------|-----------|--------------|
| Total params | 7.3B | 46.7B |
| Active params | 7.3B | 12.9B |
| Experts | 1 (dense) | 8 per layer |
| Active experts | 1 | 2 |
| Inference cost | Baseline | ~1.8x baseline |
| Quality | Good | Matches LLaMA-2 70B |

---

## Results

### Mixtral-8x7B Performance

```
Benchmarks:

              Mixtral-8x7B   LLaMA-2 70B   GPT-3.5
MMLU          70.6%          69.8%          70.0%
HellaSwag     84.4%          85.3%          85.5%
ARC-Challenge 66.4%          64.6%          85.2%
GSM8K         74.4%          56.8%          57.1%
HumanEval     40.2%          29.9%          48.1%

Mixtral ≈ LLaMA-2 70B quality at 12.9B active params!
~5x less compute per token
```

### Inference Speed

```
Mixtral-8x7B vs LLaMA-2 70B:
- 6x faster inference (fewer active params)
- 3.5x less GPU memory needed for active computation
- BUT: Need to store all 46.7B params in memory
- Trade-off: More memory, much faster compute
```

---

## Expert Specialization

```
Analysis of what each expert learns:

Expert 1: Often selected for mathematical text
Expert 2: Frequently handles code tokens
Expert 3: Strong on natural language (English)
Expert 4: Often handles multilingual content
...

Experts develop NATURAL specialization
No explicit assignment — emerges from training
But specialization is soft, not hard boundaries
```

---

## 15-Point Quick Summary

1. **Sparse activation** — only K of N experts active per token
2. **Massive capacity, manageable compute** — 47B total, 13B active
3. **Router/gating network** selects Top-K experts per token
4. **Load balancing loss** prevents expert collapse
5. **Mixtral-8x7B matches LLaMA-2 70B** on most benchmarks
6. **6x faster inference** than equivalent dense model
7. **Each FFN replaced** with N parallel FFN experts + router
8. **Top-2 routing** (Mixtral) — each token uses 2 of 8 experts
9. **Natural expert specialization** emerges during training
10. **Memory overhead** — must store all experts (46.7B params)
11. **Softmax gating** with learnable routing weights
12. **Used by GPT-4** (rumored), Gemini, and other frontier models
13. **Open-source** (Mixtral) — free to research and deploy
14. **Scales to any number of experts** (DeepSeek: 256 experts)
15. **Best quality-per-FLOP** architecture available
