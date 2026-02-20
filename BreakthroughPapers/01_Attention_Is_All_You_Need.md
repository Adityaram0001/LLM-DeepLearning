# Attention is All You Need (2017)

**Authors:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, Illia Polosukhin

**Institution:** Google Brain & Google Research

**Publication:** NIPS 2017

**Paper Link:** https://arxiv.org/abs/1706.03762

**The Genesis Paper:** Introduced the Transformer architecture that would revolutionize NLP and become the foundation for all modern LLMs.

---

## Core Innovation

**Revolutionary Change:** Replaced recurrent networks (RNNs/LSTMs) entirely with self-attention mechanisms, enabling:
1. Fully parallel processing (no sequential dependencies)
2. Better long-range dependencies (O(1) vs O(n) path length)
3. More efficient training and inference

**Key Insight:** "Attention is all you need" - you don't need recurrence or convolution to process sequences effectively.

---

## Mathematical Formulations

### 1. Scaled Dot-Product Attention

**Formula:**
```
Attention(Q, K, V) = softmax(QK^T / √d_k) V

where:
- Q (queries): [n × d_k]
- K (keys): [n × d_k]  
- V (values): [n × d_v]
- n: sequence length
- d_k: dimension of queries/keys
- d_v: dimension of values
- √d_k: scaling factor to prevent softmax saturation
```

**Step-by-step computation:**
```
1. Compute similarity scores: S = QK^T  # [n × n]
2. Scale: S_scaled = S / √d_k
3. Normalize to probabilities: A = softmax(S_scaled, dim=-1)  # [n × n]
4. Weighted sum of values: Output = AV  # [n × d_v]
```

**Why scaling by √d_k?**
- Without scaling, when d_k is large (e.g., 512), dot products grow large
- Large dot products → softmax saturates → tiny gradients
- Scaling keeps values in range where softmax has good gradients

**Mathematical justification:**
```
If q, k ~ N(0, 1):
Var(qᵀk) = d_k
Std(qᵀk) = √d_k

Dividing by √d_k normalizes: Var(qᵀk / √d_k) = 1
```

---

### 2. Multi-Head Attention

**Formula:**
```
MultiHead(Q, K, V) = Concat(head₁, head₂, ..., headₕ)W^O

where head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)

Parameter matrices:
- W_i^Q ∈ ℝ^(d_model × d_k)
- W_i^K ∈ ℝ^(d_model × d_k)
- W_i^V ∈ ℝ^(d_model × d_v)
- W^O ∈ ℝ^(hd_v × d_model)
```

**Typical configuration:**
```
h = 8 (number of heads in paper)
d_model = 512
d_k = d_v = d_model / h = 64

Each head operates on a 64-dimensional subspace
Concatenated output: 8 × 64 = 512 dimensions
```

**Computation complexity:**
```
Single-head: O(n² · d²)
Multi-head (h=8, d_k = d/8): O(h · n² · (d/h)²) = O(n² · d²/h)
With 8 heads: ~8x more expressive, similar total computation
```

---

### 3. Positional Encoding

**Formula:**
```
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

where:
- pos: position in sequence (0, 1, 2, ..., n-1)
- i: dimension index (0, 1, ..., d_model/2 - 1)
- Even dimensions: sine function
- Odd dimensions: cosine function
```

**Properties:**
1. **Unique:** Each position gets unique encoding
2. **Continuous:** Nearby positions have similar encodings
3. **Relative positions:** PE(pos+k) can be expressed as linear function of PE(pos)
4. **Deterministic:** No learned parameters
5. **Extrapolation:** Can handle sequences longer than seen during training

**Why sine/cosine?**
```
For any fixed offset k:
PE(pos+k) = [sin(pos+k),cos(pos+k)] can be written as linear transform of [sin(pos),cos(pos)]
This allows model to easily learn to attend by relative positions
```

---

### 4. Feed-Forward Networks (FFN)

**Formula:**
```
FFN(x) = max(0, xW₁ + b₁)W₂ + b₂

where:
- W₁ ∈ ℝ^(d_model × d_ff)  # Expansion
- W₂ ∈ ℝ^(d_ff × d_model)  # Projection  
- d_ff = 4 × d_model  # In paper: d_ff = 2048, d_model = 512
- ReLU activation: max(0, x)
```

**Why needed:**
- Attention is mostly linear (weighted sums)
- FFN adds non-linearity and additional capacity
- Applied position-wise (independently to each position)

**Parameters per FFN:**
```
W₁: 512 × 2048 = 1,048,576
W₂: 2048 × 512 = 1,048,576
Total: ~2.1M parameters per layer
Compare to attention: ~1M parameters
FFN has most of the parameters!
```

---

### 5. Layer Normalization

**Formula:**
```
LayerNorm(x) = γ ⊙ (x - μ) / σ + β

where:
- μ = mean(x)  # Mean across features
- σ = std(x)   # Standard deviation across features
- γ, β: learned scale and shift parameters
- ⊙: element-wise multiplication
- ε: small constant (10⁻⁶) for numerical stability
````

---

### 6. Residual Connections

**Formula:**
```
Output = LayerNorm(x + Sublayer(x))

where Sublayer is either:
- Multi-head attention
- Feed-forward network
```

**In original paper (Post-LN):**
```
x₁ = LayerNorm(x + MultiHeadAttention(x))
x₂ = LayerNorm(x₁ + FFN(x₁))
```

---

## Architecture Details

### Encoder Structure

**One encoder layer:**
```
1. Multi-Head Self-Attention
   - Input: x
   - Output: MultiHeadAttention(x, x, x)
   - Residual + LayerNorm
   
2. Position-wise Feed-Forward
   - Input: output from step 1
   - Output: FFN(input)
   - Residual + LayerNorm
```

**Full encoder:**
- Stack N=6 identical layers
- Each layer has two sub-layers
- Total: 12 sub-layers

### Decoder Structure

**One decoder layer:**
```
1. Masked Multi-Head Self-Attention
   - Causal mask prevents attending to future positions
   - Ensures position i can only attend to positions ≤ i
   
2. Multi-Head Cross-Attention
   - Query: from decoder
   - Key, Value: from encoder output
   - Allows decoder to attend to encoder representations
   
3. Position-wise Feed-Forward
   - Same as encoder
```

**Full decoder:**
- Stack N=6 identical layers  
- Each layer has three sub-layers
- Total: 18 sub-layers

### Complete Architecture

```
Input Sequence
    ↓
Input Embedding (learned) + Positional Encoding (fixed)
    ↓
Encoder (6 layers) → Encoder Output
    ↓
Decoder Input: Target Sequence (shifted right)
    ↓
Output Embedding + Positional Encoding
    ↓
Decoder (6 layers, with cross-attention to encoder output)
    ↓
Linear Projection + Softmax
    ↓
Output Probabilities
```

---

## Training Details

### Model Configurations

**Base Model:**
```
- Layers (N): 6 (encoder) + 6 (decoder)
- d_model: 512
- d_ff: 2048
- Attention heads (h): 8
- d_k = d_v: 64
- Dropout: 0.1
- Total parameters: ~65M
```

**Big Model:**
```
- Layers (N): 6 + 6
- d_model: 1024
- d_ff: 4096
- Attention heads (h): 16
- d_k = d_v: 64
- Dropout: 0.3
- Total parameters: ~213M
```

### Optimization

**Optimizer:** Adam
```
β₁ = 0.9
β₂ = 0.98  # Different from default 0.999
ε = 10⁻⁹
```

**Learning Rate Schedule:**
```
lr = d_model^(-0.5) · min(step^(-0.5), step · warmup_steps^(-1.5))

- warmup_steps = 4000
- Increases linearly for first 4000 steps
- Then decreases proportionally to inverse square root of step number
```

**Regularization:**
- Dropout: 0.1 (base) or 0.3 (big)
- Applied to:
  - Output of each sub-layer (before residual addition)
  - Sums of embeddings and positional encodings
  - Attention weights

### Training Data

**WMT 2014 English-German:**
- 4.5M sentence pairs
- 116M English tokens, 110M German tokens
- Byte-pair encoding (BPE)
- Vocabulary: ~37K tokens (shared)

**WMT 2014 English-French:**
- 36M sentence pairs
- Vocabulary: 32K word-pieces

**Batch Size:**
- ~25,000 source tokens
- ~25,000 target tokens per batch

### Hardware & Time

**Base Model:**
- Hardware: 8 NVIDIA P100 GPUs
- Training time: 12 hours (100K steps)
- Cost: ~$500-$1000 (estimated)

**Big Model:**
- Hardware: 8 NVIDIA P100 GPUs
- Training time: 3.5 days (300K steps)
- Cost: ~$5000-$10K (estimated)

---

## Results

### Machine Translation Performance

**WMT 2014 English-to-German:**
```
Previous SOTA (ensemble of RNN models): 26.4 BLEU
Transformer (base): 27.3 BLEU (+0.9)
Transformer (big): 28.4 BLEU (+2.0) ← New SOTA
```

**WMT 2014 English-to-French:**
```
Previous SOTA: 40.4 BLEU  
Transformer (big): 41.8 BLEU (+1.4) ← New SOTA
```

### Training Efficiency

**Speed Comparison (to reach same performance):**
```
RNN/LSTM models: ~2-4 weeks
Transformer Base: 12 hours (24-48x faster!)
```

**Why faster:**
- Parallel processing (all positions at once)
- No sequential dependencies
- Better GPU utilization

### Model Size vs Performance

```
Transformer Base (65M params): 27.3 BLEU
RNN Ensemble (200M+ params): 26.4 BLEU

Better performance with 3x fewer parameters!
```

---

## Complexity Analysis

### Time Complexity per Layer

| Layer Type | Complexity | Sequential Ops | Maximum Path Length |
|------------|------------|----------------|---------------------|
| **Self-Attention** | O(n² · d) | O(1) | O(1) |
| **Recurrent (LSTM)** | O(n · d²) | O(n) | O(n) |
| **Convolutional** | O(k · n · d²) | O(1) | O(log_k(n)) |

**Advantages of Self-Attention:**
- **Maximum path length O(1):** Any position can attend to any other in one step
- **Sequential operations O(1):** All positions computed in parallel
- Only downside: O(n²) complexity in sequence length (becomes issue for very long sequences)

### Memory Complexity

**Attention scores:**
- Shape: [batch, heads, seq_len, seq_len]
- For n=512, h=8: 8 × 512 × 512 = 2M values per sample
- Quadratic in sequence length

**This motivated later work:**
- Sparse attention patterns
- Flash Attention
- Linear complexity attention (Performers, etc.)

---

## Ablation Studies

The paper conducted extensive ablations to validate design choices:

**1. Number of attention heads:**
```
h=1 (single head): 26.0 BLEU
h=4: 26.4 BLEU  
h=8: 26.7 BLEU  ← Optimal
h=16: 26.0 BLEU (too many heads hurt)
```

**2. Attention head size:**
```
Keeping h × d_k = 512 constant:
- Smaller d_k, more heads: Better
- Larger d_k, fewer heads: Worse
Sweet spot: h=8, d_k=64
```

**3. Positional encoding:**
```
No positional info: Fails completely
Learned positional: 26.5 BLEU
Sinusoidal positional: 26.4 BLEU
→ Both work, sinusoidal has advantage of extrapolation
```

**4. Dropout:**
```
No dropout: Overfits
Dropout 0.1: 26.7 BLEU ← Optimal for base
Dropout 0.3: Better for big model
```

---

## Impact & Legacy

### Immediate Impact (2017-2018)

1. **Machine Translation:** Became new standard, replacing RNN/LSTM models
2. **Speed:** 10-50x faster training than previous SOTA
3. **Simplicity:** Simpler architecture than hierarchical/attention-augmented RNNs

### Medium-term Impact (2018-2020)

1. **BERT (2018):** Encoder-only Transformer for NLU tasks
2. **GPT-2 (2019):** Decoder-only Transformer for generation
3. **T5 (2020):** Text-to-text framework built on Transformers
4. **Widespread adoption:** Transformers replaced RNNs for almost all NLP tasks

### Long-term Impact (2020-2026)

1. **Foundation for all LLMs:** GPT-3, GPT-4, LLaMA, Gemini all use Transformer architecture
2. **Beyond NLP:**
   - Vision Transformers (ViT): Image classification
   - CLIP: Vision-language models
   - Whisper: Speech recognition
   - AlphaFold2: Protein structure prediction
3. **Architectural innovations:**
   - Sparse attention patterns
   - Long-context extensions
   - Multi-modal Transformers
4. **Scaling laws:** Enabled training of 100B+ parameter models

### Citation Impact

- Most cited AI paper of all time
- As of 2026: 150,000+ citations
- Referenced by virtually every modern LLM paper

---

## Key Innovations Summary

1. **Self-Attention Mechanism:** Replace recurrence with attention-based connections
2. **Scaled Dot-Product:** Simple, efficient, differentiable attention
3. **Multi-Head Attention:** Multiple representation subspaces
4. **Positional Encoding:** Inject sequence order without recurrence
5. **Position-wise FFN:** Additional non-linear transformations
6. **Residual Connections:** Enable deep networks (though only 6 layers in paper)
7. **Layer Normalization:** Stabilize training
8. **Parallel Processing:** No sequential dependencies

---

## Limitations & Future Directions

### Identified Limitations

1. **Quadratic complexity:** O(n²) in sequence length
2. **Fixed context window:** Cannot process arbitrarily long sequences
3. **No inherent recurrence:** Must fit all context in one forward pass

### Subsequent Improvements

1. **Transformer-XL (2019):** Segment-level recurrence
2. **Longformer (2020):** Sparse attention patterns
3. **Flash Attention (2022):** Memory-efficient attention
4. **RoPE (2021):** Better positional encodings
5. **Mixture of Experts:** Scale parameters without scaling compute

---

## 15-Point Quick Summary

1. **Eliminated recurrence** - pure attention-based architecture, no LSTM/GRU
2. **Self-attention mechanism** - all positions attend to all positions
3. **Scaled dot-product** - QK^T/√d_k prevents softmax saturation
4. **Multi-head attention** - 8 parallel attention heads, different subspaces
5. **Positional encoding** - sin/cos functions inject order information
6. **Encoder-decoder** - 6-layer encoder, 6-layer decoder
7. **FFN dimension 4x** - 2048 FFN vs 512 model dimension
8. **Parallel processing** - O(1) sequential operations vs O(n) for RNNs
9. **Maximum path length O(1)** - direct connections between any positions
10. **New SOTA** - 28.4 BLEU EN-DE, 41.8 BLEU EN-FR
11. **12x faster** - 12 hours vs weeks for previous models
12. **Trained on 8 P100s** in 3.5 days for big model
13. **Simple and effective** - replaced complex LSTM architectures
14. **Residual + LayerNorm** - stabilizes deep network training
15. **Foundation for modern AI** - BERT, GPT, and all LLMs build on this

---

**Recommended Next Papers:**
- BERT (2018) - Shows power of pre-training Transformers
- GPT-2 (2019) - Decoder-only architecture for generation
- Transformer-XL (2019) - Extending context length
