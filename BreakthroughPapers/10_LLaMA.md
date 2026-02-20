# LLaMA: Open and Efficient Foundation Language Models (2023)

**Authors:** Hugo Touvron, Thibaut Lavril, Gautier Izacard, et al.

**Institution:** Meta AI (FAIR)

**Paper Link:** https://arxiv.org/abs/2302.13971

**The Open-Source Paper:** Proved that small, well-trained open models can match or beat proprietary giants, democratizing LLM research.

---

## Core Innovation

LLaMA showed that by following Chinchilla scaling laws and training smaller models on much more data, you can match GPT-3 (175B) with a 13B model, and match Chinchilla (70B) with a 65B model — all open-source.

```
Key claim validated:
LLaMA-13B > GPT-3 (175B) on most benchmarks
Despite being 13× smaller!
```

---

## Architecture

**Key architectural choices (different from GPT-3):**

```
1. Pre-LayerNorm with RMSNorm (not LayerNorm)
   RMSNorm(x) = x / RMS(x) × γ
   RMS(x) = √(1/n × ∑xᵢ²)
   
   Why: Simpler, faster, no mean subtraction
   Same quality with less compute

2. SwiGLU activation (not GELU or ReLU)
   SwiGLU(x, W₁, W₃) = Swish(xW₁) ⊗ (xW₃)
   Swish(x) = x × σ(x)
   
   Why: Empirically better than GELU
   Requires 3 weight matrices instead of 2 in FFN

3. Rotary Position Embeddings (RoPE)
   Instead of learned/absolute position embeddings
   Applies rotation to Q,K vectors based on position
   
   R(θₘ) = [[cos(mθ₁), -sin(mθ₁)],
             [sin(mθ₁), cos(mθ₁)],
             ..., 
             [cos(mθ_{d/2}), -sin(mθ_{d/2})],
             [sin(mθ_{d/2}), cos(mθ_{d/2})]]
   
   θᵢ = 10000^(-2(i-1)/d)
   
   Why: Better extrapolation to longer sequences
   Position information encoded in attention dot product
   
4. Grouped Query Attention (GQA) - in LLaMA 2
   Share K,V heads across multiple Q heads
   Reduces KV-cache memory for inference

5. No bias terms in linear layers
   Removes all bias parameters → fewer params, no quality loss
```

**Model sizes:**

| Model | Params | Layers | d_model | Heads | d_ff | Context |
|-------|--------|--------|---------|-------|------|---------|
| LLaMA-7B | 6.7B | 32 | 4096 | 32 | 11008 | 2048 |
| LLaMA-13B | 13.0B | 40 | 5120 | 40 | 13824 | 2048 |
| LLaMA-33B | 32.5B | 60 | 6656 | 52 | 17920 | 2048 |
| LLaMA-65B | 65.2B | 80 | 8192 | 64 | 22016 | 2048 |

**Note:** d_ff = 2/3 × 4d (adjusted for SwiGLU's 3 matrices)

---

## Training Details

**Dataset:**

| Source | Tokens | Sampling % | Purpose |
|--------|--------|------------|---------|
| CommonCrawl (CCNet) | 3.3T → 67% | English Wikipedia-like quality filter |
| C4 | 783B | 15% | Cleaned web text |
| GitHub | 328B | 4.5% | Code |
| Wikipedia | 83B | 4.5% | Factual knowledge |
| Books | 85B | 4.5% | Long-form reasoning |
| ArXiv | 92B | 2.5% | Scientific text |
| StackExchange | 78B | 2% | Q&A format |

**Total: ~1.4T tokens for 65B model (~1T for 7B)**

```
Data mix follows the "include code" insight:
4.5% GitHub + 2% StackExchange = 6.5% code
Code training improves reasoning on ALL tasks
Even non-code benchmarks improve with code in training
```

**Training configuration:**
```
Optimizer: AdamW (β₁=0.9, β₂=0.95, ε=10⁻⁵)
Weight decay: 0.1
Learning rate: Cosine schedule with warmup
  - 7B: 3.0 × 10⁻⁴
  - 13B: 3.0 × 10⁻⁴
  - 33B: 1.5 × 10⁻⁴
  - 65B: 1.5 × 10⁻⁴
Warmup steps: 2,000
Gradient clipping: 1.0
Batch size: 4M tokens (7B/13B), 4M tokens (33B/65B)
BF16 mixed precision
```

**Hardware & Cost:**
```
LLaMA-7B: 82,432 GPU-hours on A100 80GB
LLaMA-13B: 135,168 GPU-hours
LLaMA-33B: 530,432 GPU-hours
LLaMA-65B: 1,022,362 GPU-hours

LLaMA-65B: 2048 A100 GPUs for ~21 days
Estimated cost: ~$2-5M

Energy: 2,638 MWh CO₂ emissions: 1,015 tCO₂eq
```

---

## Results

### Comparison with GPT-3 and Chinchilla

```
Common Sense Reasoning:

            Params    BoolQ    PIQA    HellaSwag    WinoGrande
GPT-3       175B      60.5     81.0    78.9         70.2
Chinchilla   70B      83.7     81.8    80.8         74.9
LLaMA-7B     6.7B     76.5     79.8    76.1         70.1
LLaMA-13B    13B      78.1     80.1    79.2         73.0
LLaMA-33B    33B      83.1     82.3    82.8         76.0
LLaMA-65B    65B      85.3     82.8    84.2         77.0

LLaMA-13B ≈ GPT-3 (175B) with 13× fewer params ✓
LLaMA-65B > Chinchilla (70B) on most tasks ✓
```

### Massive Multitask Language Understanding (MMLU)

```
GPT-3 175B (5-shot): 43.9%
Chinchilla 70B: 67.5%
LLaMA-7B: 35.1%
LLaMA-13B: 46.9%
LLaMA-33B: 57.8%
LLaMA-65B: 63.4%

LLaMA-65B is close to Chinchilla but slightly below
Still remarkable for an open-source model
```

### Code Generation (HumanEval)

```
LLaMA-7B: 10.5% pass@1
LLaMA-13B: 15.8%
LLaMA-33B: 21.7%
LLaMA-65B: 23.7%

Competitive given code is only 6.5% of training data
```

---

## Impact & Legacy

1. **Democratized LLMs** — open weights for research community
2. **Launched open-source LLM ecosystem** — Alpaca, Vicuna, CodeLlama
3. **Proved Chinchilla recipe works** — smaller + more data = better
4. **Architecture innovations** — RMSNorm, SwiGLU, RoPE became standard
5. **Led to LLaMA 2 and 3** — Meta's continued open-source commitment
6. **Thousands of fine-tuned variants** on Hugging Face
7. **Enabled consumer-grade LLMs** — 7B fits on gaming GPUs

---

## 15-Point Quick Summary

1. **7B to 65B parameter family** — all open-source
2. **LLaMA-13B matches GPT-3 175B** on most benchmarks
3. **Trained on 1-1.4T tokens** following Chinchilla scaling
4. **RMSNorm** instead of LayerNorm (simpler, faster)
5. **SwiGLU activation** instead of GELU (better quality)
6. **Rotary Positional Embeddings (RoPE)** for position encoding
7. **No bias terms** in linear layers
8. **SentencePiece BPE** with 32K vocabulary
9. **6.5% code** in training data improves all tasks
10. **2048 A100 GPUs for 21 days** for 65B model
11. **Cosine LR schedule** with 2000 step warmup
12. **Publicly released weights** to research community
13. **Spawned massive ecosystem** — Alpaca, Vicuna, hundreds of fine-tunes
14. **Architecture became template** for Mistral, Mixtral, and others
15. **Most impactful open-source release** in LLM history
