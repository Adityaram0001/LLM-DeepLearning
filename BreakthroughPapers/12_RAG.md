# Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (RAG, 2020)

**Authors:** Patrick Lewis, Ethan Perez, Aleksandra Piktus, et al.

**Institution:** Facebook AI Research (FAIR) / UCL / NYU

**Paper Link:** https://arxiv.org/abs/2005.11401

**The Grounding Paper:** Combined retrieval with generation, enabling LLMs to access external knowledge and produce factually grounded responses.

---

## Core Innovation

RAG augments language model generation with a retrieval step: before generating an answer, the model searches a knowledge base for relevant documents and conditions its output on the retrieved evidence.

```
Standard LM: question → LM → answer (from parametric memory only)
RAG:         question → retriever → documents → LM → answer (grounded)
```

---

## Mathematical Formulations

### 1. RAG-Sequence Model

```
Treat the retrieved document as a single latent variable for the entire output:

P(y|x) = Σ_z P(z|x) · P(y|z,x)

Where:
- x: input query
- y: output sequence
- z: retrieved document
- P(z|x): retriever probability (top-K approximation)
- P(y|z,x): generator probability conditioned on retrieved doc

P(y|z,x) = ∏_t P(y_t | x, z, y_{1:t-1})

For each document z, generate COMPLETE sequence, then marginalize
```

### 2. RAG-Token Model

```
Different document can be retrieved for each output token:

P(y|x) = ∏_t Σ_z P(z|x) · P(y_t | x, z, y_{1:t-1})

Per-token marginalization allows different facts from different documents
More flexible but more expensive
```

### 3. Retriever: DPR (Dense Passage Retrieval)

```
Dual-encoder architecture:

query embedding: q = BERT_q(x) ∈ ℝ^d
document embedding: d = BERT_d(z) ∈ ℝ^d

Relevance score: f(x, z) = q^T · d = BERT_q(x)^T · BERT_d(z)

P(z|x) = exp(f(x,z)) / Σ_{z'∈Z} exp(f(x,z'))

Top-K approximation: only consider K most relevant documents
K = 5 or 10 in practice (using MIPS - Maximum Inner Product Search)
```

### 4. Generator: BART

```
Seq2seq model with cross-attention to retrieved document:

Input to generator: [x ; z]  (concatenation of query and document)
Output: y (autoregressive generation)

Standard cross-entropy loss on output tokens
Back-propagate through generator AND retriever (end-to-end)
```

---

## Architecture

```
┌─────────────────────────────────────────┐
│  Input Query x: "When was Einstein born?"│
└──────────────┬──────────────────────────┘
               │
    ┌──────────▼──────────┐
    │  BERT Query Encoder  │
    │  q = BERT_q(x)       │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐        ┌──────────────────┐
    │   MIPS Search        │◄──────│ Document Index    │
    │   (FAISS)            │       │ (Wikipedia, 21M)  │
    │   Top-K documents    │       │ Pre-encoded by    │
    └──────────┬──────────┘       │ BERT_d            │
               │                   └──────────────────┘
    ┌──────────▼──────────┐
    │  Retrieved docs z₁..zₖ│
    │  with scores P(zᵢ|x)  │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │  BART Generator      │
    │  P(y|x, z₁..zₖ)     │
    │  Marginalize over z   │
    └──────────┬──────────┘
               │
    ┌──────────▼──────────┐
    │  Output: "March 14,   │
    │  1879"                │
    └─────────────────────┘
```

---

## Training

```
End-to-end training:
- Retriever (DPR) and generator (BART) trained jointly
- Retriever initialized from pre-trained DPR
- Generator initialized from pre-trained BART-large
- Document index: English Wikipedia (21M passages of 100 words)
- FAISS index for approximate nearest neighbor search

No supervision for retrieval!
Retriever learns which documents help the generator
Through gradient flow: generator loss → retriever
```

---

## Results

### Open-Domain Question Answering

```
Natural Questions (NQ):
Extractive models (DPR + reader): 41.5 EM
RAG-Token: 44.5 EM (+3.0) ← New SOTA
RAG-Sequence: 44.1 EM

TriviaQA:
Previous SOTA: 57.5 EM
RAG-Token: 56.8 EM (competitive)

WebQuestions:
Previous SOTA: 42.4 EM
RAG-Token: 45.5 EM (+3.1) ← New SOTA
```

### Knowledge-Intensive Generation

```
Jeopardy Question Generation:
RAG generates more specific and factual questions
Human judges preferred RAG responses

FEVER (Fact Verification):
RAG-Sequence: 72.6% accuracy
Competitive with specialized fact-checking models

MS-MARCO:
RAG produces more natural, abstractive answers
Rather than just extracting spans
```

### Advantages over Closed-Book Models

```
T5-11B (closed-book): 34.5 EM on NQ
T5-11B + SSM: 36.6 EM
RAG-Token (400M + retriever): 44.5 EM

RAG with much smaller model beats 11B closed-book!
Knowledge stored in index, not model parameters
```

---

## Impact & Legacy

1. **Defined RAG paradigm** — term "RAG" originated from this paper
2. **Foundation for production QA** — ChatGPT, Bing, Perplexity all use RAG
3. **Knowledge externalization** — store facts in DB, not model weights
4. **Updateable knowledge** — swap index without retraining model
5. **Reduced hallucination** — grounded responses
6. **Industry standard** by 2024 — virtually every enterprise LLM app uses RAG
7. **Spawned entire ecosystem** — vector DBs, embedding models, chunking strategies

---

## 15-Point Quick Summary

1. **Retrieval + Generation** combined in one framework
2. **RAG-Sequence** marginalized over docs per sequence
3. **RAG-Token** marginalized over docs per token (more flexible)
4. **DPR retriever** encodes queries and docs into dense vectors
5. **BART generator** conditions on retrieved evidence
6. **End-to-end training** — retriever learns from generator loss
7. **Wikipedia as knowledge base** — 21M passages indexed
8. **FAISS for fast retrieval** — approximate nearest neighbor
9. **44.5 EM on Natural Questions** — beaten previous SOTA by +3
10. **Smaller model beats T5-11B** on knowledge tasks
11. **Coined the term "RAG"** now used across the industry
12. **Updatable knowledge** without retraining the model
13. **Reduces hallucination** by grounding in retrieved facts
14. **No retrieval supervision** — learned end-to-end
15. **Foundation for modern AI assistants** (ChatGPT + search, Perplexity)
