# LoRA: Low-Rank Adaptation of Large Language Models (2021)

**Authors:** Edward Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen

**Institution:** Microsoft Research

**Paper Link:** https://arxiv.org/abs/2106.09685

**The Democratization Paper:** Made fine-tuning billion-parameter models accessible to everyone by training only tiny low-rank matrices.

---

## Core Problem

Fine-tuning GPT-3 (175B) requires:
```
Full fine-tuning:
- Store 175B parameters × 4 bytes = 700 GB (FP32)
- Gradients: 700 GB
- Optimizer states (Adam m, v): 1,400 GB
- Total: ~2,800 GB = 2.8 TB GPU memory!
- Need 35+ A100 80GB GPUs just for one task
- Checkpoint size: 700 GB per task
```

---

## Core Innovation

Instead of modifying all weights during fine-tuning, add small trainable low-rank matrices alongside frozen pre-trained weights.

**Key mathematical insight:** The weight changes during fine-tuning (ΔW) have very low intrinsic rank — they can be well-approximated by the product of two much smaller matrices.

---

## Mathematical Formulations

### 1. Standard Fine-tuning vs LoRA

**Full fine-tuning:**
```
W_new = W_pretrained + ΔW
ΔW ∈ ℝ^(d × k)  — full rank update

Parameters to learn: d × k
For GPT-3 attention: d=12288, k=12288 → 150M per matrix
```

**LoRA:**
```
W_new = W_pretrained + BA

Where:
- W_pretrained ∈ ℝ^(d × k): frozen (not trained)
- B ∈ ℝ^(d × r): trainable (DOWN projection)
- A ∈ ℝ^(r × k): trainable (UP projection)
- r << min(d, k): rank (typically 1-64, usually 4-16)

Parameters to learn: r × (d + k)
For GPT-3: r=8, d=12288, k=12288 → 196K per matrix
Reduction: 150M → 196K = 768x fewer parameters!
```

### 2. Forward Pass

```
Standard: h = Wx

LoRA: h = Wx + BAx = Wx + B(Ax)
           ↑frozen    ↑trainable

Computation flow:
x → [W (frozen)] → Wx
x → [A (r×k)] → Ax → [B (d×r)] → BAx
                                     ↓
                              Wx + BAx = h
```

### 3. Initialization

```
A: Random Gaussian initialization, A ~ N(0, σ²)
B: Zero initialization, B = 0

At initialization: BA = 0 × random = 0
→ Model starts EXACTLY at pre-trained weights
→ No disruption of pre-trained knowledge at start
→ Gradually learns task-specific adaptations
```

### 4. Scaling Factor

```
h = Wx + (α/r) · BAx

Where:
- α: constant hyperparameter (typically α = 2r or α = r)
- Division by r normalizes for rank

Purpose: When changing r, don't need to retune learning rate
If r doubles, the per-parameter effect halves → α/r keeps it consistent
```

### 5. Deployment (Zero Overhead)

```
Option 1: Merge weights (permanent)
W_deployed = W_pretrained + BA
→ Exact same architecture, no overhead at all!
→ Same inference speed as original model

Option 2: Keep separate (switchable)
h = Wx + BAx
→ Tiny overhead (r is very small)
→ Can swap LoRA adapters for different tasks instantly
```

---

## Where to Apply LoRA

**Studied in the paper:**

| Target | Quality | Parameters | Recommendation |
|--------|---------|------------|----------------|
| W_q only | Good | Low | ✓ Decent |
| W_v only | Good | Low | ✓ Decent |
| W_q + W_v | Better | Medium | ✓✓ Common choice |
| W_q + W_k + W_v + W_o | Best | Higher | ✓✓✓ Recommended |
| FFN (W_1, W_2) | Moderate gain | Many params | Optional |

**Best practice:** Apply to all attention projection matrices (Q, K, V, O)

**Why attention matrices?**
```
Attention captures:
- What information to focus on (task-specific)
- How to combine information (relationship-specific)
- These change significantly between tasks

FFN captures:
- Factual knowledge (more static)
- Feature transformations (less task-specific)
- These change less between tasks
```

---

## Results

### RoBERTa-base (125M) on GLUE

```
Full fine-tuning: 88.5
LoRA (r=8): 88.3 (-0.2) ← Nearly identical!

Trainable parameters:
Full: 125M (100%)
LoRA: 0.3M (0.24%)

420x fewer parameters, same quality!
```

### GPT-3 175B

```
WikiSQL (table QA):
Full FT (hypothetical): N/A (too expensive)
LoRA (r=4): 73.4% accuracy
Only 4.7M trainable params (0.0027% of model!)

SAMSum (summarization):
LoRA (r=4): Comparable to full fine-tuning
Storage: 35MB per task vs 350GB for full checkpoint

MultiNLI:
Adapter baseline: 89.5%
LoRA (r=8): 90.5% (+1.0, better!)
Fewer params and better quality!
```

### Rank Ablation

```
r=1:  87.3 on GLUE (surprisingly good!)
r=2:  87.8
r=4:  88.1
r=8:  88.3 ← Diminishing returns
r=16: 88.3
r=64: 88.4

Even rank 1 (!!!) captures most of the task-specific information
Strongly supports low-rank hypothesis
```

### Comparison with Other Methods

| Method | Trainable % | Inference Latency | GLUE Avg |
|--------|------------|-------------------|----------|
| Full FT | 100% | Baseline | 88.5 |
| BitFit | 0.08% | Same | 85.6 |
| Prefix Tuning | 0.1% | +6% slower | 86.7 |
| Adapters (Houlsby) | 3.6% | +12% slower | 87.9 |
| **LoRA (r=8)** | **0.24%** | **Same** | **88.3** |

**LoRA wins:** Highest quality among PEFT methods AND no inference overhead

---

## Theoretical Analysis

### Why Low-Rank Works

**The intrinsic dimensionality hypothesis:**
```
Pre-trained models occupy a small subspace of the full parameter space
Fine-tuning moves within this subspace, not across all dimensions

Evidence from paper:
- Random projection to r=4 subspace captures 92% of fine-tuning gain
- Pre-trained weights have high effective rank
- But CHANGES in weights (ΔW) have very low rank

Analogy:
A city has 3D coordinates (latitude, longitude, altitude)
But moving between neighborhoods mainly changes 1 dimension (direction)
The "movement" is low-rank even though the "space" is high-dimensional
```

### Correlation with Pre-trained Weights

```
The paper showed:
W_pretrained has rank ~768 (full rank)
ΔW = BA has rank r ≈ 4-8

But ΔW aligns with the "useful" directions of W_pretrained
Not random low-rank — specifically the task-relevant subspace
```

---

## Practical Guide

```python
from peft import LoraConfig, get_peft_model

# Configuration
lora_config = LoraConfig(
    r=16,                          # Rank
    lora_alpha=32,                 # Scaling (usually 2×r)
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,             # Regularization
    bias="none",                   # Don't train biases
    task_type="CAUSAL_LM"
)

# Apply LoRA
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()
# trainable params: 4,194,304 || all params: 6,742,609,920 || trainable%: 0.06%

# Train normally
trainer = Trainer(model=model, ...)
trainer.train()

# Save (tiny checkpoint)
model.save_pretrained("my_lora_adapter")  # ~35 MB

# Load and merge for deployment
model = model.merge_and_unload()  # Merged, no overhead
```

---

## Impact & Legacy

1. **Democratized LLM fine-tuning** - anyone with a consumer GPU can customize LLMs
2. **Multi-task serving** - one base model + many LoRA adapters
3. **Hugging Face PEFT** - standard library with 100K+ downloads/month
4. **Led to QLoRA** - combining quantization and LoRA
5. **Industry standard** - most LLM fine-tuning uses LoRA
6. **Research catalyst** - thousands of follow-up papers
7. **Edge deployment** - enables fine-tuning on limited hardware

---

## 20-Point Quick Summary

1. **Low-rank decomposition** of weight updates: ΔW = BA
2. **Rank r typically 4-16** - even r=1 works surprisingly well
3. **10,000x fewer trainable parameters** than full fine-tuning
4. **No inference overhead** - can merge BA into W before deployment
5. **Initialize B=0, A~Gaussian** - starts exactly at pre-trained weights
6. **Scaling factor α/r** enables changing rank without retuning LR
7. **Applied to attention matrices** (Q, K, V, O) for best results
8. **Matches full fine-tuning quality** (~99%) with 0.1-1% params
9. **35MB checkpoints** vs 700GB for GPT-3 (20,000x smaller)
10. **Task switching in milliseconds** by swapping LoRA adapters
11. **Works on any linear layer** - flexible and general
12. **Higher learning rates** than full FT (3e-4 to 1e-3 typical)
13. **Proven on GPT-3 175B** and smaller models
14. **Better than adapters** - simpler, fewer params, no overhead
15. **Memory efficient** - don't store full gradient history
16. **Composable** - can combine multiple LoRA adapters
17. **Spawned QLoRA** - 4-bit base + LoRA for extreme efficiency
18. **Hugging Face PEFT** - most popular implementation
19. **Consumer GPU fine-tuning** - LLaMA-7B on RTX 4090
20. **Industry standard** by 2024 - dominant PEFT method
