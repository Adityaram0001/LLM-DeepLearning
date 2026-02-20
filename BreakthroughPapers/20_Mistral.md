# Mistral 7B (2023)

**Authors:** Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, et al.

**Institution:** Mistral AI

**Paper Link:** https://arxiv.org/abs/2310.06825

**The Efficiency Paper:** A 7B model that outperforms LLaMA-2 13B on all benchmarks through architectural innovations — Sliding Window Attention and Grouped Query Attention.

---

## Core Innovation

Mistral-7B combines architectural efficiency improvements that together create a model punching far above its weight class.

---

## Key Architecture Features

### 1. Sliding Window Attention (SWA)

```
Standard attention: Each token attends to ALL previous tokens
  Cost: O(n²) for sequence length n

Sliding Window: Each token attends to only W previous tokens
  Cost: O(n × W) — linear in sequence length!

Window size W = 4096 in Mistral-7B

Layer 1: Token sees positions [t-4096, t]
Layer 2: Through residual, sees [t-8192, t]
Layer k: Effective receptive field = k × W

With 32 layers: 32 × 4096 = 131,072 effective context!
Information flows through layers, expanding the receptive field
```

### 2. Rolling Buffer KV-Cache

```
Standard KV-cache: Store KV for ALL positions → grows linearly
  Memory: t × 2 × d_head per head (grows forever!)

Rolling buffer: Only store last W positions in circular buffer
  Memory: W × 2 × d_head per head (fixed at W!)

Position       0  1  2  3  4  5  6  7  ...
Cache slot     0  1  2  3  0  1  2  3  ... (mod W, circular)

Never exceeds W × memory regardless of sequence length!
```

### 3. Pre-fill and Chunking

```
For long prompts, process in chunks:
Chunk 1: [token 0-4095] → compute attention within
Chunk 2: [token 4096-8191] → attend to [0-8191] via SWA
...

Efficient for long prompts in production
Cache management handles chunk boundaries
```

---

## Results

```
Mistral-7B vs LLaMA-2 13B (almost 2× larger):

              Mistral-7B   LLaMA-2 13B   Winner
MMLU          60.1%        55.0%         Mistral (+5.1%)
HellaSwag     81.3%        80.7%         Mistral (+0.6%)
ARC-Challenge 63.0%        59.4%         Mistral (+3.6%)
GSM8K         52.1%        28.7%         Mistral (+23.4%!)
HumanEval     30.5%        18.9%         Mistral (+11.6%)

Mistral-7B beats LLaMA-2 13B on EVERY benchmark
Despite being 46% smaller!
```

---

## 10-Point Quick Summary

1. **7B model beats LLaMA-2 13B** on all benchmarks
2. **Sliding Window Attention** — attend to last W=4096 tokens per layer
3. **Rolling Buffer KV-cache** — fixed memory regardless of sequence length
4. **GQA with 8 KV heads** (32 query heads) — efficient inference
5. **Effective 131K context** through 32 layers of SWA
6. **RoPE position encoding**, RMSNorm, SwiGLU (LLaMA architecture)
7. **Open-source** with Apache 2.0 license
8. **+23.4% on GSM8K** — enormous math reasoning improvement
9. **Foundation for Mixtral** and Mistral's commercial models
10. **Proved architectural innovation > raw scale** for efficiency
