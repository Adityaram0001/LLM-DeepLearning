# FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (2022)

**Authors:** Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré

**Institution:** Stanford University

**Paper Link:** https://arxiv.org/abs/2205.14135

**The Systems Paper:** Made attention 2-4x faster and memory-efficient through IO-aware computation, enabling longer context windows and faster training.

---

## Core Problem

Standard attention is slow not because of computation, but because of **memory bandwidth** — moving data between GPU HBM (high-bandwidth memory) and SRAM (fast on-chip cache) is the bottleneck.

```
GPU Memory Hierarchy:
SRAM (on-chip): ~20 MB, ~19 TB/s bandwidth  ← Very fast, very small
HBM (off-chip): 40-80 GB, ~1.5 TB/s bandwidth ← Large, but 12x slower

Standard attention:
1. Load Q, K from HBM → SRAM
2. Compute S = QK^T, write S to HBM     ← N×N matrix!
3. Load S from HBM → SRAM
4. Compute P = softmax(S), write P to HBM ← N×N matrix again!
5. Load P and V from HBM → SRAM
6. Compute O = PV, write O to HBM

Reads/writes N×N attention matrix MULTIPLE TIMES to slow HBM
For N=4096, S is 4096×4096 = 67M elements = 128 MB per head!
```

---

## Core Innovation

FlashAttention computes attention using **tiling** — processing small blocks at a time in fast SRAM, never materializing the full N×N attention matrix in GPU memory.

```
Key insight: Compute attention in tiles

Instead of:
Q(N×d) × K^T(d×N) = S(N×N) → softmax → P(N×N) × V(N×d) = O(N×d)
                      ↑ This N×N matrix is the problem

FlashAttention:
For each tile of Q:
  For each tile of K, V:
    Compute partial attention in SRAM
    Accumulate results without storing full S or P
    Use online softmax to avoid materializing full attention matrix
```

---

## Mathematical Formulations

### 1. Standard Attention

```
S = QK^T / √d_k        ∈ ℝ^(N×N)
P = softmax(S)          ∈ ℝ^(N×N)
O = PV                  ∈ ℝ^(N×d)

Memory: O(N² + Nd) — quadratic in N
IO complexity: Θ(Nd + N²) reads/writes to HBM
```

### 2. Online Softmax (key trick)

```
Standard softmax requires two passes:
Pass 1: max_i = max(s_1, ..., s_N)           (find max for stability)
Pass 2: softmax_i = exp(s_i - max) / Σ exp(s_j - max)  (compute softmax)

Online softmax (single pass, tiled):
For each new block of values:
  m_new = max(m_old, max(block))             (update running max)
  l_new = l_old × exp(m_old - m_new) + Σ exp(block - m_new)  (update sum)
  O_new = O_old × exp(m_old - m_new) × (l_old/l_new) + ...   (rescale output)

Can process blocks incrementally without storing full S matrix!
```

### 3. Tiling Algorithm

```
FlashAttention Algorithm:

Inputs: Q, K, V ∈ ℝ^(N×d) in HBM
Output: O ∈ ℝ^(N×d) in HBM

1. Set block sizes: B_r = ceil(M / 4d), B_c = ceil(M / 4d)
   (M = SRAM size)

2. Initialize O = 0, l = 0, m = -∞ in HBM

3. Divide Q into T_r = ceil(N/B_r) blocks
   Divide K, V into T_c = ceil(N/B_c) blocks

4. For each Q block i = 1 to T_r:
     Load Q_i from HBM to SRAM
     For each K, V block j = 1 to T_c:
       Load K_j, V_j from HBM to SRAM
       Compute S_ij = Q_i K_j^T             (in SRAM, small!)
       Compute m_ij = rowmax(S_ij)           (local max)
       Compute P_ij = exp(S_ij - m_ij)       (local softmax numerator)
       Update running statistics (m, l)
       Update O_i
     Write O_i to HBM

Total HBM reads: O(N²d²/M) — much less than standard O(Nd + N²)
Memory: O(N) — linear! No N×N matrix stored
```

---

## Memory Comparison

```
Sequence length N = 4096, d = 128, 32 heads:

Standard Attention:
- Attention matrix S: N×N×32 = 4096×4096×32 × 4 bytes = 2 GB
- Softmax P: Same = 2 GB
- Total extra: ~4 GB per layer
- For 32 layers: ~128 GB just for attention matrices!

FlashAttention:
- No S or P stored in HBM
- Only block-sized tiles in SRAM (~100 KB)
- Total extra: ~0 GB
- Memory: O(N) instead of O(N²)
```

---

## Results

### Training Speed

```
BERT-large training:
Standard attention: 1.0× (baseline)
FlashAttention: 1.15× (15% faster)

GPT-2 training:
Standard: 1.0×
FlashAttention: 2.4× faster (for long sequences)

Speed improvement increases with sequence length:
N=512: ~1.3× speedup
N=1024: ~1.7× speedup
N=2048: ~2.4× speedup
N=4096: ~3.5× speedup
```

### Longer Context

```
Without FlashAttention: GPT-2 max context = 1024 tokens (OOM at longer)
With FlashAttention: GPT-2 can train with 4096 tokens (4× longer!)

Enabled by eliminating O(N²) memory requirement
```

### Quality

```
FlashAttention is EXACT (not approximate!)
Same numerical output as standard attention
Just computed differently (reordered operations)

No quality trade-off — pure engineering improvement
```

---

## FlashAttention-2 and 3

```
FlashAttention-2 (2023):
- 2× faster than FlashAttention
- Better parallelism across GPU thread blocks
- Reached 50-73% of theoretical peak FLOPS
- Standard attention: only 25-40% utilization

FlashAttention-3 (2024):
- Optimized for Hopper architecture (H100)
- Uses FP8 tensor cores
- Asynchronous memory operations
- Up to 1.5-2× faster than FA-2 on H100
```

---

## 15-Point Quick Summary

1. **IO-aware attention** — optimizes data movement, not just computation
2. **Tiling algorithm** — processes attention in small SRAM-sized blocks
3. **Online softmax** — computes softmax incrementally without full N×N matrix
4. **O(N) memory** instead of O(N²) — linear, not quadratic
5. **Exact computation** — numerically identical to standard attention
6. **2-4× faster** than standard attention for long sequences
7. **Enables longer context** — 4-16× longer sequences fit in memory
8. **No approximation** — unlike sparse/linear attention methods
9. **GPU SRAM vs HBM** — exploits memory hierarchy
10. **Used by virtually every LLM** since 2023
11. **Kernel-level optimization** — custom CUDA kernels
12. **Backward pass too** — gradient computation also tiled
13. **FlashAttention-2** — 2× faster with better parallelism
14. **FlashAttention-3** — optimized for H100 with FP8
15. **Most impactful systems paper** for LLM training
