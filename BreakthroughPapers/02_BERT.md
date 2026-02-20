# BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding (2018)

**Authors:** Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova

**Institution:** Google AI Language

**Publication:** NAACL 2019

**Paper Link:** https://arxiv.org/abs/1810.04805

**The Revolution:** Proved that bidirectional pre-training on unlabeled data, followed by simple fine-tuning, can crush task-specific architectures across virtually all NLP tasks.

---

## Core Innovation

BERT introduced **bidirectional** pre-training for Transformers. Previous models (GPT) could only look left-to-right. BERT uses both left AND right context simultaneously via Masked Language Modeling.

**Key insight:** Understanding language requires seeing the full context, not just what came before.

```
Unidirectional (GPT): "The bank of the ___"
Model sees only left context → might predict "account" (financial)

Bidirectional (BERT): "The bank of the ___ was flooded"
Model sees both directions → correctly predicts "river" (geographical)
```

---

## Mathematical Formulations

### 1. Masked Language Modeling (MLM)

**Procedure:**
```
1. Randomly select 15% of tokens for prediction
2. Of those 15%:
   - 80%: Replace with [MASK] token
   - 10%: Replace with random token
   - 10%: Keep original token

3. Predict the original tokens at masked positions
```

**Loss function:**
```
L_MLM = -∑_{i ∈ masked} log P(x_i | x_\masked)

Where:
- x_i: original token at position i
- x_\masked: all tokens with masking applied
- Sum only over masked positions (not all tokens)
```

**Why the 80/10/10 split?**
```
Problem: [MASK] token never appears during fine-tuning
If always replace with [MASK], model learns to only predict when it sees [MASK]

Solution:
- 80% [MASK]: Model learns to predict masked tokens (main objective)
- 10% random: Model must always be ready to correct (can't trust any token)
- 10% original: Model must decide if token is correct (avoids bias toward always replacing)
```

**Example:**
```
Original: "The cat sat on the mat"
Token selection (15%): selected "cat" (position 1)

80% chance: "The [MASK] sat on the mat" → predict "cat"
10% chance: "The dog sat on the mat" → predict "cat"  
10% chance: "The cat sat on the mat" → predict "cat" (confirm it's correct)
```

### 2. Next Sentence Prediction (NSP)

**Procedure:**
```
Input: [CLS] Sentence A [SEP] Sentence B [SEP]

50% of pairs: B is actual next sentence (label: IsNext)
50% of pairs: B is random sentence (label: NotNext)

Example (positive):
[CLS] The cat sat on the mat [SEP] It was a sunny day [SEP] → IsNext

Example (negative):
[CLS] The cat sat on the mat [SEP] Python is a programming language [SEP] → NotNext
```

**Loss function:**
```
L_NSP = -[y·log P(IsNext) + (1-y)·log P(NotNext)]

Where:
- y = 1 if B is actual next sentence
- y = 0 if B is random
- P computed from [CLS] token's hidden state
```

**Combined pre-training loss:**
```
L_total = L_MLM + L_NSP
```

**Note:** RoBERTa (2019) later showed NSP is unnecessary and even harmful. Removing it improves performance.

### 3. Input Representation

**Three embeddings summed together:**
```
Input = Token Embedding + Segment Embedding + Position Embedding

Token Embedding: WordPiece vocabulary of 30,522 tokens
Segment Embedding: Binary (Segment A or Segment B)
Position Embedding: Learned, max 512 positions

Final embedding = E_token + E_segment + E_position
All three are ℝ^(d_model) = ℝ^768 for BERT-base
```

### 4. Fine-tuning Formulation

**For classification (e.g., sentiment):**
```
h_[CLS] = BERT(input)[0]  # Hidden state of [CLS] token, ℝ^768
logits = W · h_[CLS] + b   # W ∈ ℝ^(num_classes × 768)
P(class) = softmax(logits)
L = CrossEntropy(P, y_true)

Only W, b are new parameters!
All BERT parameters are fine-tuned with small LR
```

**For token classification (NER):**
```
h_i = BERT(input)[i]  # Hidden state of each token
logits_i = W · h_i + b
P(tag_i) = softmax(logits_i)

Each token gets its own prediction
```

**For question answering (SQuAD):**
```
Input: [CLS] Question [SEP] Context [SEP]

For each context token i:
P(start_i) = softmax(W_start · h_i)  # Probability answer starts here
P(end_i) = softmax(W_end · h_i)      # Probability answer ends here

Answer span = argmax P(start_i) × P(end_j) where j ≥ i
```

---

## Architecture Details

**BERT-Base:**
```
- Layers (L): 12
- Hidden size (H): 768
- Attention heads (A): 12
- Head dimension: 768/12 = 64
- FFN intermediate size: 3072 (4H)
- Parameters: 110M
- Activation: GELU
```

**BERT-Large:**
```
- Layers: 24
- Hidden size: 1024
- Attention heads: 16
- Head dimension: 64
- FFN intermediate size: 4096
- Parameters: 340M
- Activation: GELU
```

**Key architectural choices:**
- Encoder-only (no decoder, no causal mask)
- Bidirectional self-attention (all positions see all other positions)
- GELU activation (not ReLU)
- Post-LayerNorm (original Transformer ordering)
- Learned positional embeddings (max 512)
- WordPiece tokenization (30K vocab)

---

## Pre-training Details

**Data:**
```
BooksCorpus: 800M words (11,038 unpublished books)
English Wikipedia: 2,500M words (text only, no tables/lists)
Total: ~3.3B words ≈ 16 GB of raw text
```

**Training configuration:**
```
Batch size: 256 sequences
Sequence length: 128 tokens (first 90% of steps), 512 tokens (last 10%)
Total steps: 1,000,000
Optimizer: Adam (lr=1e-4, β₁=0.9, β₂=0.999)
Learning rate: Linear warmup over 10,000 steps, then linear decay
Dropout: 0.1 on all layers
Weight decay: 0.01 (L2 regularization)
```

**Two-phase training strategy:**
```
Phase 1 (900K steps): Sequence length = 128
  - Faster training (shorter sequences)
  - Model learns word-level and short-range patterns

Phase 2 (100K steps): Sequence length = 512
  - Model learns long-range dependencies
  - Position embeddings for positions 128-512 get trained
```

**Hardware & cost:**
```
BERT-Base: 4 Cloud TPU Pods (16 TPU chips), 4 days
BERT-Large: 16 Cloud TPU Pods (64 TPU chips), 4 days
Estimated cost: $10,000-$20,000 (2018 prices)
```

---

## Results

### GLUE Benchmark (9 NLU tasks)

```
Previous SOTA (ELMo + task-specific): 75.1
GPT-1 (OpenAI): 72.8
BERT-Base: 79.6 (+4.5 over SOTA)
BERT-Large: 82.1 (+7.0 over SOTA) ← Massive improvement!
Human baseline: 87.1
```

**Individual GLUE tasks:**

| Task | Type | Previous SOTA | BERT-Large | Improvement |
|------|------|--------------|------------|-------------|
| MNLI | NLI | 80.6 | 86.7 | +6.1 |
| QQP | Paraphrase | 66.1 | 72.1 | +6.0 |
| QNLI | NLI | 87.4 | 92.7 | +5.3 |
| SST-2 | Sentiment | 93.5 | 94.9 | +1.4 |
| CoLA | Acceptability | 35.0 | 60.5 | +25.5 |
| STS-B | Similarity | 81.0 | 87.6 | +6.6 |
| MRPC | Paraphrase | 84.4 | 89.3 | +4.9 |
| RTE | NLI | 56.0 | 70.1 | +14.1 |

### SQuAD (Question Answering)

```
SQuAD 1.1 (extractive QA):
Previous SOTA: 87.4 F1
BERT-Large: 93.2 F1 (+5.8)
Human performance: 91.2 F1
→ BERT beat human performance for the first time!

SQuAD 2.0 (with unanswerable questions):
Previous SOTA: 66.3 F1
BERT-Large: 83.1 F1 (+16.8)
```

### Named Entity Recognition (CoNLL-2003)

```
Previous SOTA: 92.0 F1
BERT-Large: 92.8 F1 (+0.8)
```

---

## Ablation Studies

**1. Effect of model size:**
```
BERT-Small (L=4, H=512): 77.6 on GLUE
BERT-Base (L=12, H=768): 79.6
BERT-Large (L=24, H=1024): 82.1

Bigger consistently better (within this range)
```

**2. Effect of pre-training tasks:**
```
MLM + NSP: 82.1 on GLUE (standard BERT)
MLM only (no NSP): 81.9 on GLUE (+0.2 on some tasks!)
Left-to-right LM (no masking): 78.3 on GLUE

Key finding: MLM is essential, NSP is questionable
```

**3. Effect of pre-training steps:**
```
Steps 500K: 79.8 on GLUE
Steps 1M: 82.1 on GLUE
Steps 2M: 82.3 on GLUE (diminishing returns)

Most quality comes from 500K-1M steps
```

**4. Feature extraction vs fine-tuning:**
```
Feature extraction (freeze BERT, train classifier): 77.8
Fine-tuning (update all parameters): 82.1

Fine-tuning significantly better (+4.3 on GLUE)
But feature extraction still useful for some applications
```

---

## Impact & Legacy

### Immediate Impact

1. **Pre-training + fine-tuning paradigm:** Became THE standard approach for NLP
2. **GLUE dominance:** BERT variants dominated leaderboards for years
3. **Google Search:** Deployed in 2019, biggest change in 5 years
4. **Transfer learning for NLP:** Proved that large-scale pre-training works

### BERT Variants & Offspring

| Model | Year | Innovation |
|-------|------|------------|
| **RoBERTa** | 2019 | Removed NSP, more data, longer training → better |
| **ALBERT** | 2019 | Parameter sharing → 18x smaller with similar quality |
| **DistilBERT** | 2019 | Knowledge distillation → 60% size, 97% performance |
| **DeBERTa** | 2020 | Disentangled attention → beat human on SuperGLUE |
| **ELECTRA** | 2020 | Replaced token detection → more efficient training |
| **SpanBERT** | 2019 | Span masking → better for QA and coreference |
| **XLM-RoBERTa** | 2020 | Multilingual → 100+ languages |

### Limitations

1. **Not for generation:** Bidirectional attention can't generate text autoregressively
2. **512 token limit:** Can't process long documents
3. **[MASK] token mismatch:** [MASK] appears in training but not inference
4. **NSP was wrong:** Later shown to hurt more than help
5. **Static masking:** Same tokens masked every epoch (fixed by RoBERTa)
6. **Superseded by GPT-style:** Decoder-only models now dominate (2023+)

### Where BERT is Still Used (2025-2026)

Despite GPT-style models dominating, BERT excels at:
- **Embeddings:** Sentence-BERT for semantic search
- **Fast classification:** 100x faster inference than GPT models
- **Named Entity Recognition:** Still competitive
- **Information retrieval:** Document ranking
- **Production systems:** Where latency matters more than generality

---

## 20-Point Quick Summary

1. **Bidirectional Transformer encoder** - sees both left and right context simultaneously
2. **Masked Language Modeling (MLM)** - randomly mask 15% of tokens, predict them
3. **Next Sentence Prediction (NSP)** - predict if two sentences are consecutive (later shown unnecessary)
4. **80/10/10 masking strategy** - 80% [MASK], 10% random, 10% keep original
5. **Pre-train on 3.3B words** from BooksCorpus + Wikipedia
6. **WordPiece tokenization** with 30,522 vocabulary
7. **Two model sizes** - Base (110M) and Large (340M) parameters
8. **GELU activation** instead of ReLU (better for NLP)
9. **Learned positional embeddings** with max length 512
10. **[CLS] token** aggregates sequence representation for classification
11. **[SEP] token** separates sentence pairs
12. **Smashed GLUE benchmark** by +7 points over previous SOTA
13. **Beat human performance** on SQuAD 1.1 (93.2 vs 91.2 F1)
14. **Pre-training + fine-tuning paradigm** became the NLP standard
15. **Fine-tuning is simple** - add one output layer, train 2-4 epochs
16. **Only need 1K-10K labeled examples** for excellent fine-tuning
17. **Trained for 4 days on 64 TPUs** (~$20K compute cost)
18. **Deployed in Google Search** in 2019 (biggest improvement in 5 years)
19. **Spawned dozens of variants** - RoBERTa, ALBERT, DistilBERT, DeBERTa
20. **Still used today** for embeddings, classification, and NER where speed matters

---

**Recommended Next Papers:**
- RoBERTa (2019) - Fixes BERT's training recipe
- GPT-2 (2019) - The decoder-only alternative
- DeBERTa (2020) - Further improvements to BERT architecture
