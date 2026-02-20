# RoFormer: Enhanced Transformer with Rotary Position Embedding (RoPE, 2021)

**Authors:** Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu

**Paper Link:** https://arxiv.org/abs/2104.09864

**The Position Paper:** Introduced Rotary Position Embeddings, now the default position encoding for LLaMA, Mistral, GPT-NeoX, and most modern LLMs.

---

## Core Problem

How should Transformers encode position information?

```
Absolute Position (original Transformer, BERT):
  Embedding[pos] = learned vector for each position
  Problem: Can't generalize to sequences longer than training

Sinusoidal Position (original Transformer):
  PE(pos, 2i) = sin(pos / 10000^(2i/d))
  PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
  Problem: Added to embeddings, not to attention directly

Relative Position (T5):
  bias(i-j) for attention score
  Problem: Learns scalar biases, limited expressiveness
```

---

## Mathematical Formulation

### 1. Core Idea

```
Encode position by ROTATING query and key vectors:

f_q(x_m, m) = R(mθ) · W_q · x_m    (rotate query at position m)
f_k(x_n, n) = R(nθ) · W_k · x_n    (rotate key at position n)

Attention score:
q_m^T · k_n = (R(mθ) · W_q · x_m)^T · (R(nθ) · W_k · x_n)
             = x_m^T · W_q^T · R((m-n)θ) · W_k · x_n

The rotation ONLY depends on relative position (m-n)!
Relative position naturally emerges from absolute rotations
```

### 2. Rotation Matrix (2D case)

```
For a 2D subspace:

R(θ) = [[cos(θ), -sin(θ)],
        [sin(θ),  cos(θ)]]

Applied to query at position m:
[q₁', q₂'] = R(mθ) · [q₁, q₂]
            = [q₁·cos(mθ) - q₂·sin(mθ),
               q₁·sin(mθ) + q₂·cos(mθ)]
```

### 3. Full d-dimensional RoPE

```
Split d dimensions into d/2 pairs, each with different frequency:

θᵢ = 10000^(-2(i-1)/d),  for i = 1, ..., d/2

R(mΘ) = diag(R₁(mθ₁), R₂(mθ₂), ..., R_{d/2}(mθ_{d/2}))

Where each Rᵢ is the 2×2 rotation matrix at frequency θᵢ

Low-frequency pairs: Encode long-range position
High-frequency pairs: Encode fine-grained position
```

### 4. Efficient Implementation

```python
# Efficient RoPE (no matrix multiplication needed!)
def apply_rope(x, positions):
    # x: [batch, seq_len, d]
    d = x.shape[-1]
    
    # Generate frequencies
    freqs = 1.0 / (10000 ** (torch.arange(0, d, 2) / d))
    
    # Position × frequency
    angles = positions[:, None] * freqs[None, :]  # [seq_len, d/2]
    
    # Split into pairs and rotate
    x1, x2 = x[..., ::2], x[..., 1::2]
    
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    
    x_rotated = torch.stack([
        x1 * cos_a - x2 * sin_a,  # Rotated component 1
        x1 * sin_a + x2 * cos_a   # Rotated component 2
    ], dim=-1).flatten(-2)
    
    return x_rotated
```

---

## Key Properties

```
1. Relative position: q_m^T · k_n depends only on (m-n)
2. Decaying distance: Inner product decreases for far-apart tokens
3. No learned parameters: Purely deterministic (deterministic function of position)
4. Flexible: Can extrapolate to longer sequences (with NTK scaling)
5. Efficient: Just element-wise multiply (no matrix ops)
```

---

## Adoption

```
Models using RoPE:
- LLaMA 1/2/3 ✓
- Mistral / Mixtral ✓
- GPT-NeoX ✓
- PaLM / Gemini ✓
- Falcon ✓
- CodeLlama ✓
- Qwen ✓
Essentially ALL modern open-source LLMs
```

---

## 12-Point Quick Summary

1. **Rotary position encoding** — encode position via rotation of Q/K vectors
2. **Relative position emerges** from absolute rotations mathematically
3. **No learned parameters** — purely based on sinusoidal frequencies
4. **θᵢ = 10000^(-2i/d)** — multi-frequency rotation
5. **Split d dimensions into d/2 pairs** — each with unique frequency
6. **Efficient** — just element-wise multiply, no matrix ops
7. **Decaying distance** — far-apart tokens have lower attention
8. **Extrapolates to longer sequences** (with NTK-aware scaling)
9. **Default for modern LLMs** — LLaMA, Mistral, PaLM, Falcon
10. **Better than learned position** — generalizes to unseen lengths
11. **Better than absolute sinusoidal** — directly in attention, not embedding
12. **NTK-scaled RoPE** extends context without retraining
