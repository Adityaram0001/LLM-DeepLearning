# GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints (2023)

**Authors:** Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yinfei Yang, Siddhartha Mishra, Santiago Ontañón

**Institution:** Google Research

**Paper Link:** https://arxiv.org/abs/2305.13245

---

## Core Innovation

Grouped Query Attention reduces KV-cache memory by sharing Key and Value heads across groups of Query heads, achieving near MHA quality with near MQA speed.

```
Multi-Head Attention (MHA):     H query heads, H key heads, H value heads
Multi-Query Attention (MQA):    H query heads, 1 key head, 1 value head
Grouped-Query Attention (GQA):  H query heads, G key heads, G value heads
                                (G groups, each with H/G query heads sharing 1 KV pair)

MHA: Best quality, most memory
MQA: Fastest, least memory, some quality loss
GQA: Best trade-off — near MHA quality, near MQA speed
```

---

## Mathematical Formulation

```
Standard MHA (H=32 heads):
Q_1...Q_32, K_1...K_32, V_1...V_32
Each head has its own Q, K, V
KV-cache per token: 32 × 2 × d_head × 2 bytes

GQA-8 (8 KV groups for 32 Q heads):
Q_1...Q_32, K_1...K_8, V_1...V_8
Each KV pair shared by 4 query heads
KV-cache per token: 8 × 2 × d_head × 2 bytes (4× reduction!)

Attention for query head i in group g:
    Attention(Q_i, K_g, V_g) = softmax(Q_i K_g^T / √d_k) V_g
```

**KV-Cache Memory Comparison (LLaMA-70B, d_head=128):**
```
MHA (64 KV heads): 64 × 2 × 128 × 2 = 32 KB per token per layer
GQA-8 (8 KV heads): 8 × 2 × 128 × 2 = 4 KB per token per layer
MQA (1 KV head): 1 × 2 × 128 × 2 = 0.5 KB per token per layer

For 4096 tokens, 80 layers:
MHA:   32 × 80 × 4096 = 10 GB
GQA-8: 4 × 80 × 4096 = 1.25 GB ← 8× reduction!
MQA:   0.5 × 80 × 4096 = 0.16 GB
```

---

## Converting MHA to GQA

```
Uptrain existing MHA checkpoint to GQA:
1. Group H key heads into G groups (H/G heads per group)
2. Mean-pool the key heads within each group
3. Do the same for value heads
4. Continue training for small fraction (~5%) of original training

K_group_g = mean(K_{g×(H/G)+1}, ..., K_{(g+1)×(H/G)})

This "uptraining" converts pre-trained MHA models to GQA
with minimal quality loss and minimal additional training!
```

---

## Results

```
T5-XXL (uptraining from MHA to GQA):

Quality (SuperGLUE):
MHA:   90.4 (baseline)
GQA-8: 90.3 (-0.1, negligible loss!)
MQA:   89.8 (-0.6)

Inference speed:
MHA:   1.0× baseline
GQA-8: 1.7× faster
MQA:   1.9× faster
```

**Adoption:**
- LLaMA-2 70B: GQA with 8 KV heads (64 query heads)
- LLaMA-3: GQA across all model sizes
- Mistral-7B: GQA with 8 KV heads (32 query heads)

---

## 10-Point Quick Summary

1. **Share KV heads across query head groups** — interpolation between MHA and MQA
2. **8× KV-cache reduction** with GQA-8 vs MHA
3. **Negligible quality loss** (-0.1 on SuperGLUE)
4. **1.7× faster inference** than MHA
5. **Uptraining from MHA** — convert existing checkpoints with ~5% extra training
6. **Mean-pool KV heads** to initialize GQA groups
7. **Used by LLaMA-2/3, Mistral** and most modern LLMs
8. **Longer sequences possible** due to reduced KV-cache
9. **Better than MQA** quality, nearly as fast
10. **Standard choice** for production LLMs (2024+)
