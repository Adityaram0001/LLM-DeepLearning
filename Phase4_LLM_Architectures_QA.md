# Phase 4: LLM Architectures & Model Families - Q&A

## Architecture Variants

### Q1: What are the three Transformer architecture variants and when should you use each?

**A:** The three variants are **encoder-only**, **decoder-only**, and **encoder-decoder**. Each excels at different tasks.

**1. Encoder-Only (BERT, RoBERTa, DeBERTa):**
```
Input:  "The [MASK] sat on the mat"
Output: "cat" (per-token or per-sequence predictions)

Architecture:
- Bidirectional self-attention (sees full context)
- No causal mask
- Outputs hidden states, not generated text

Best for:
- Classification (sentiment, topic, intent)
- Named Entity Recognition (NER)
- Extractive QA (find answer span in text)
- Embeddings/semantic search
- Token-level prediction

Not for: Text generation
```

**2. Decoder-Only (GPT, LLaMA, Mistral):**
```
Input:  "The cat sat"
Output: "on" (next token prediction)

Architecture:
- Causal self-attention (only sees left context)
- Triangular causal mask prevents looking ahead
- Autoregressive generation (one token at a time)

Best for:
- Text generation (stories, code, chat)
- Zero/few-shot tasks via prompting
- General-purpose AI assistants
- In-context learning

Dominates: GPT-4, Claude, Gemini, LLaMA 3 — all decoder-only
```

**3. Encoder-Decoder (T5, BART, mT5):**
```
Input:  "translate English to French: Hello world"
Output: "Bonjour le monde"

Architecture:
- Encoder: bidirectional attention on input
- Decoder: causal attention on output + cross-attention to encoder
- Explicit separation of understanding and generation

Best for:
- Translation
- Summarization
- Seq2seq tasks
- When input and output have different structure

Declining: Most new models are decoder-only (simpler, more flexible)
```

**Decision matrix:**

| Task | Best Architecture | Why |
|------|------------------|-----|
| Sentiment classification | Encoder | Fast, bidirectional |
| Chatbot | Decoder | Generative, flexible |
| Translation | Encoder-decoder | Input ≠ output structure |
| Code generation | Decoder | Autoregressive natural fit |
| NER | Encoder | Per-token classification |
| Summarization | Either decoder or enc-dec | Both work well |
| Semantic search | Encoder | Embedding quality |

---

### Q2: What are the key differences between the GPT family (GPT-1 through GPT-4)?

**A:** Each GPT model brought fundamental advances in scale, capability, and training methodology.

| Feature | GPT-1 (2018) | GPT-2 (2019) | GPT-3 (2020) | GPT-4 (2023) |
|---------|-------------|-------------|-------------|-------------|
| **Params** | 117M | 1.5B | 175B | ~1.76T (rumored) |
| **Layers** | 12 | 48 | 96 | Unknown |
| **Context** | 512 | 1024 | 2048 | 8K/32K/128K |
| **Data** | BooksCorpus | WebText (40GB) | 300B tokens | 10T+ tokens |
| **Key innovation** | Transfer learning | Zero-shot | Few-shot | Multimodal |
| **Training** | Pre-train + FT | Pre-train only | In-context learning | RLHF + MoE |
| **Norm** | Post-LN | Pre-LN | Pre-LN | Unknown |
| **Tokenizer** | BPE (40K) | Byte BPE (50K) | Byte BPE (50K) | ~100K |

**Evolutionary path:**
```
GPT-1: "Pre-training + fine-tuning works for NLP"
GPT-2: "Big enough models can zero-shot"
GPT-3: "175B parameters unlock few-shot in-context learning"
GPT-4: "Multimodal + MoE + RLHF = near-human reasoning"
```

---

### Q3: How does the LLaMA family compare across versions (LLaMA 1, 2, 3)?

**A:** Each LLaMA version brought significant improvements in architecture, data, and capabilities.

| Feature | LLaMA 1 (2023) | LLaMA 2 (2023) | LLaMA 3 (2024) |
|---------|---------------|---------------|---------------|
| **Sizes** | 7B, 13B, 33B, 65B | 7B, 13B, 70B | 8B, 70B, 405B |
| **Context** | 2048 | 4096 | 8192 (128K with 3.1) |
| **Vocab** | 32K | 32K | 128K |
| **Training tokens** | 1-1.4T | 2T | 15T+ |
| **Attention** | MHA | GQA (70B) | GQA (all sizes) |
| **License** | Research only | Commercial (limited) | Open (commercial) |
| **Chat model** | No | LLaMA-2-Chat (RLHF) | LLaMA-3-Instruct |
| **MMLU (70B)** | 63.4% | 68.9% | 79.5% |

**Key improvements per version:**
```
LLaMA 1 → 2:
- 2× more training data (1T → 2T tokens)
- GQA for efficient 70B inference
- Chat model with RLHF (LLaMA-2-Chat)
- Doubled context (2K → 4K)
- Commercial license

LLaMA 2 → 3:
- 7.5× more training data (2T → 15T tokens)
- 4× vocabulary (32K → 128K) — better multilingual
- Better code and reasoning
- 405B flagship model
- 128K context (with 3.1)
```

---

### Q4: What is Mistral/Mixtral and why did they disrupt the industry?

**A:** Mistral AI built models that punch far above their weight class through architectural innovations.

**Mistral-7B innovations:**
```
1. Sliding Window Attention (SWA)
   - Each layer attends to only W=4096 previous tokens
   - Through 32 layers: effective 131K context
   - Linear memory scaling

2. Grouped Query Attention (GQA)
   - 8 KV heads shared across 32 query heads
   - 4× less KV-cache

3. Rolling Buffer KV-Cache
   - Fixed memory regardless of sequence length
   - Circular buffer of size W

Result: 7B model beats LLaMA-2 13B on every benchmark
```

**Mixtral-8x7B (MoE):**
```
- 8 experts per MoE layer, Top-2 routing
- 46.7B total parameters, 12.9B active per token
- Matches LLaMA-2 70B at ~1/5 the inference cost
- Excellent multilingual capabilities
- Open-source with Apache 2.0 license
```

---

### Q5: What are the BERT variants and which should you use in 2025-2026?

**A:** BERT spawned many improved variants, each addressing specific limitations.

| Model | Year | Innovation | When to Use |
|-------|------|------------|-------------|
| **BERT** | 2018 | Original MLM + NSP | Legacy systems |
| **RoBERTa** | 2019 | No NSP, more data, dynamic masking | Better BERT |
| **ALBERT** | 2019 | Parameter sharing (18× smaller) | Memory-constrained |
| **DistilBERT** | 2019 | Knowledge distillation (60% size) | Production speed |
| **DeBERTa** | 2020 | Disentangled attention | Best BERT-style quality |
| **ELECTRA** | 2020 | Replaced token detection | Efficient training |
| **XLM-RoBERTa** | 2020 | Multilingual (100+ languages) | Non-English tasks |

**Recommendation for 2025-2026:**
```
Classification/NER: DeBERTa-v3 (best quality) or DistilBERT (fastest)
Embeddings: Sentence-Transformers (based on RoBERTa/MiniLM)
Multilingual: XLM-RoBERTa
Production with tight latency: DistilBERT or MiniLM
```

**DeBERTa's disentangled attention:**
```
Standard BERT: Attention uses combined content+position embeddings
DeBERTa: Separate content and position attention

attention(i,j) = content_i · content_j    (content-to-content)
              + content_i · position_j     (content-to-position)
              + position_i · content_j     (position-to-content)

This disentanglement better captures how position
and content interact in language understanding
```

---

### Q6: What is the difference between dense and sparse (MoE) models?

**A:** Dense models activate all parameters for every input; sparse models activate only a subset.

```
Dense model (LLaMA-70B):
Every token → activates ALL 70B parameters
Compute per token: 70B × 2 = 140 GFLOPs (approximate)

Sparse model (Mixtral-8x7B):
Every token → activates 2 of 8 experts + shared layers = ~12.9B params
Compute per token: ~12.9B × 2 = ~26 GFLOPs
Total capacity: 46.7B parameters

Same capacity as ~47B model
Same speed as ~13B model
Best of both worlds!
```

**Trade-offs:**

| Aspect | Dense | Sparse (MoE) |
|--------|-------|-------------|
| Compute per token | All parameters | Subset only |
| Memory | N params | N params (still need all in memory) |
| Quality per FLOP | Lower | Higher |
| Training stability | Higher | Needs load balancing |
| Code complexity | Simple | Complex routing |
| Serving | Standard | Need all experts loaded |

**Modern MoE models:**
- Mixtral-8x7B (Mistral)
- GPT-4 (rumored 8 experts)
- Gemini (rumored MoE)
- DeepSeek-V2 (128 experts, top-6)
- Grok (xAI, rumored MoE)

---

### Q7: What are the key architectural building blocks that differ across modern LLMs?

**A:** Modern LLMs choose from a menu of components:

**1. Normalization:**
```
LayerNorm (BERT, GPT-2): norm(x) = (x - μ) / (σ + ε) × γ + β
RMSNorm (LLaMA, Mistral): norm(x) = x / RMS(x) × γ
  RMS(x) = √(mean(x²))
  
RMSNorm: Simpler (no mean subtraction), slightly faster, same quality
```

**2. Activation Functions:**
```
ReLU:   f(x) = max(0, x)           → Classic, simple
GELU:   f(x) = x · Φ(x)           → BERT, GPT-2
SwiGLU: f(x, W₁, W₃) = Swish(xW₁) ⊗ xW₃  → LLaMA, Mistral, PaLM
  
SwiGLU: Best quality, 3 matrices (vs 2), slightly more params
```

**3. Position Encoding:**
```
Learned absolute: BERT, GPT-2     → Fixed max length
Sinusoidal: Original Transformer   → Deterministic, limited extrapolation
RoPE: LLaMA, Mistral, Falcon      → Rotation-based, best extrapolation
ALiBi: BLOOM, MPT                  → Linear bias, simple, infinite context
```

**4. Attention:**
```
MHA: All heads independent          → Best quality, most memory
GQA: KV heads shared in groups     → Good trade-off (LLaMA 2/3, Mistral)
MQA: Single KV head                → Fastest, some quality loss
MLA: Latent compression of KV      → DeepSeek, extreme compression
```

**5. FFN Structure:**
```
Standard: FFN(x) = W₂ · ReLU(W₁x)
GLU variant: FFN(x) = (W₂x ⊗ σ(W₃x)) · W₁
SwiGLU: FFN(x) = (Swish(W₁x) ⊗ W₃x) · W₂
  Gated variants have 3 matrices but better quality
```

**Modern LLM recipe (2024-2026):**
```
✓ Decoder-only Transformer
✓ RMSNorm (pre-norm)
✓ SwiGLU activation
✓ RoPE positional encoding
✓ GQA attention
✓ SentencePiece BPE (100K+ vocab)
✓ Flash Attention
✓ No bias terms
```

---

### Q8: What is knowledge distillation and how does it create smaller, faster models?

**A:** Knowledge distillation trains a smaller "student" model to mimic a larger "teacher" model, transferring knowledge without the full size.

**The intuition:**
```
Teacher (large model) produces SOFT predictions:
P_teacher("The capital of France is ___"):
  Paris: 0.85, Lyon: 0.08, Marseille: 0.04, London: 0.02, ...

These soft probabilities contain more information than hard labels:
- "Lyon and Marseille are also French cities"
- "London is somewhat related but wrong"
- The DISTRIBUTION teaches relationships

Hard label: Paris = 1, everything else = 0 (less informative)
```

**Distillation loss:**
```
L = α · KL(softmax(z_s/T) || softmax(z_t/T)) + (1-α) · CE(z_s, y)

Where:
- z_s: student logits
- z_t: teacher logits
- T: temperature (>1 softens distributions, typically T=2-4)
- y: true labels
- α: mixing weight (typically 0.5-0.9)
- KL: Kullback-Leibler divergence
```

**Famous distilled models:**

| Teacher | Student | Size Reduction | Quality Retained |
|---------|---------|---------------|------------------|
| BERT-base | DistilBERT | 60% (66M) | 97% |
| BERT-base | TinyBERT | 87% (14.5M) | 96% |
| GPT-3.5 | Alpaca-7B | ~25× smaller | ~80% |
| LLaMA-70B | Phi-3-mini-4k | ~18× smaller | ~85% |
| DeepSeek-R1 | R1-distill-7B | ~30× smaller | ~70% |

---

### Q9: How do multimodal LLMs (Vision-Language Models) work?

**A:** Multimodal LLMs process both images and text, enabling visual understanding and reasoning.

**Architecture approaches:**

**1. Visual encoder + LLM (LLaVA, GPT-4V):**
```
Image → Vision Encoder (CLIP ViT) → Visual tokens → Projection → LLM
Text → Tokenizer → Text tokens → LLM

Combined: [visual_tokens, text_tokens] → LLM → response

The vision encoder converts images to "visual tokens"
These are treated just like text tokens by the LLM
```

**2. Training stages (LLaVA approach):**
```
Stage 1: Pre-train alignment module
  - Freeze vision encoder AND LLM
  - Only train projection layer
  - Data: 558K image-text pairs
  - Learn to map visual features to LLM's embedding space

Stage 2: Visual instruction tuning
  - Freeze vision encoder, fine-tune LLM + projection
  - Data: 665K visual conversations (GPT-4 generated)
  - Learn to follow visual instructions
```

**3. Capabilities:**
```
- Image captioning: Describe what's in an image
- Visual QA: "How many people are in this photo?"
- Chart/graph analysis: Read data visualizations
- OCR: Extract text from images
- Spatial reasoning: "What's to the left of the cat?"
- Multi-image comparison: "What's different between these?"
```

---

### Q10: What are Small Language Models (SLMs) and why are they important?

**A:** SLMs (1-7B parameters) achieve surprisingly strong performance through training efficiency and targeted architectures, enabling edge deployment and cost-effective applications.

**The SLM revolution:**
```
Microsoft Phi-3-mini (3.8B): Matches Mixtral-8x7B on reasoning!
Google Gemma-2-2B: Competitive with 7B models
Apple OpenELM (1-3B): Designed for on-device
Meta LLaMA-3.2 (1B, 3B): Mobile-capable models
Microsoft Phi-3.5-mini: State-of-the-art for size class
```

**Why SLMs matter:**
```
1. Edge deployment: Run on phones, laptops, IoT devices
2. Cost: 10-100× cheaper inference than 70B+ models
3. Latency: <100ms response for real-time applications
4. Privacy: No data leaves the device
5. Offline: Works without internet connection
6. Customization: Affordable to fine-tune (even on consumer GPUs)
```

**SLM training strategies:**
```
1. High-quality data: Phi models trained on "textbook-quality" data
2. Over-training: Train well beyond Chinchilla-optimal ratio
   Phi-3: 3.8B params trained on 3.3T tokens (870× ratio vs 20× Chinchilla)
3. Knowledge distillation: Learn from larger teacher models
4. Curated data mix: Emphasize reasoning-heavy training data
```

**Deployment options:**
```
- Ollama: Simple CLI, runs models locally
- llama.cpp: C/C++ inference, CPU-optimized
- MLX: Apple Silicon optimized (Mac)
- ONNX Runtime: Cross-platform, mobile-ready
- TensorFlow Lite: Android/iOS
```

---

**End of Phase 4 Q&A**

*This covers LLM architectures including encoder/decoder variants, GPT family, LLaMA family, Mistral/Mixtral, BERT variants, MoE, architectural building blocks, knowledge distillation, multimodal models, and SLMs.*
