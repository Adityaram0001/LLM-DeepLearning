# Phase 5: The LLM Training Pipeline - Q&A

## Pre-training

### Q1: What is pre-training and why is it the most critical (and expensive) stage of building an LLM?

**A:** Pre-training is the stage where a model learns general language understanding by predicting text on massive corpora, before any task-specific fine-tuning.

**The three stages of LLM development:**
```
Stage 1: Pre-training (90%+ of cost)
  → Train on trillions of tokens from the internet
  → Learn grammar, facts, reasoning, syntax, world knowledge
  → Cost: $1M - $100M+

Stage 2: Supervised Fine-Tuning (SFT)
  → Train on curated instruction-response pairs
  → Learn to follow instructions, be helpful
  → Cost: $1K - $100K

Stage 3: Alignment (RLHF/DPO)
  → Train using human preferences
  → Learn to be safe, honest, not harmful
  → Cost: $10K - $500K
```

**Pre-training objectives:**

**1. Causal Language Modeling (CLM) - GPT-style:**
```
Input:  "The cat sat on"
Target: "cat sat on the"

Loss = -∑ log P(x_t | x_1, ..., x_{t-1})

Model learns to predict next token given all previous tokens
Autoregressive: left-to-right only
```

**2. Masked Language Modeling (MLM) - BERT-style:**
```
Input:  "The [MASK] sat on the mat"
Target: "cat"

Mask 15% of tokens, predict them
Bidirectional: can use left AND right context

Loss = -∑ log P(x_masked | x_unmasked)
```

**3. Span Corruption - T5-style:**
```
Input:  "The <X> on the <Y>"
Target: "<X> cat sat <Y> mat"

Corrupt spans of text, predict original
More natural than single-token masking
```

**Why pre-training is so expensive:**

```
LLaMA-2 70B training:
- Tokens processed: 2 trillion
- Training time: ~1,720,000 GPU-hours
- Hardware: ~2,000 A100 GPUs for 3+ months
- Estimated cost: $5-10M in compute

GPT-4 training (estimated):
- Tokens processed: 10+ trillion
- Training time: months on 25,000+ GPUs
- Estimated cost: $50-100M+

For comparison:
Fine-tuning LLaMA-2 7B:
- Dataset: 100K instruction pairs
- Time: ~4 hours on 8 GPUs
- Cost: ~$100-500
```

---

### Q2: Explain the AdamW optimizer and why it's the standard for LLM training.

**A:** AdamW is the optimizer used by virtually every modern LLM. It combines Adam's adaptive learning rates with decoupled weight decay.

**Standard Adam Algorithm:**
```
For each parameter θ at step t:

1. Compute gradient: g_t = ∇L(θ_t)

2. Update biased first moment (mean):
   m_t = β₁ · m_{t-1} + (1 - β₁) · g_t

3. Update biased second moment (variance):
   v_t = β₂ · v_{t-1} + (1 - β₂) · g_t²

4. Bias correction:
   m̂_t = m_t / (1 - β₁^t)
   v̂_t = v_t / (1 - β₂^t)

5. Update parameters:
   θ_t = θ_{t-1} - lr · m̂_t / (√v̂_t + ε)
```

**AdamW modification (decoupled weight decay):**
```
Standard Adam with L2 regularization:
  θ_t = θ_{t-1} - lr · (m̂_t / (√v̂_t + ε) + λ · θ_{t-1})
  Problem: weight decay is scaled by adaptive learning rate!

AdamW (correct approach):
  θ_t = θ_{t-1} - lr · m̂_t / (√v̂_t + ε) - lr · λ · θ_{t-1}
  Benefit: weight decay applied INDEPENDENTLY of gradient adaptation
```

**Why the difference matters:**

```
With Adam + L2:
- Parameters with large gradients → large adaptive LR → weak weight decay
- Parameters with small gradients → small adaptive LR → strong weight decay
- Weight decay is INCONSISTENT across parameters

With AdamW:
- All parameters get SAME weight decay regardless of gradient magnitude
- Much more consistent regularization
- Better generalization in practice
```

**Typical LLM hyperparameters:**
```python
optimizer = AdamW(
    model.parameters(),
    lr=3e-4,        # Peak learning rate
    betas=(0.9, 0.95),  # β₁ and β₂
    eps=1e-8,       # Numerical stability
    weight_decay=0.1    # Regularization strength
)
```

**Standard configuration across models:**

| Model | LR | β₁ | β₂ | Weight Decay |
|-------|-----|-----|-----|-------------|
| GPT-3 | 6e-5 | 0.9 | 0.95 | 0.1 |
| LLaMA | 3e-4 | 0.9 | 0.95 | 0.1 |
| Mistral | 3e-4 | 0.9 | 0.95 | 0.1 |
| BERT | 1e-4 | 0.9 | 0.999 | 0.01 |

**Why β₂=0.95 instead of default 0.999?**
```
Lower β₂:
- Faster adaptation to changing gradient magnitudes
- Better for LLM training where gradient distribution shifts
- More aggressive learning rate adaptation

Higher β₂ (0.999):
- Smoother but slower adaptation
- Better for stable training regimes
- Used in smaller models (BERT)
```

---

### Q3: What are learning rate schedules and why do LLMs need warmup?

**A:** Learning rate schedules control how the learning rate changes during training. Warmup is a critical initial phase.

**The warmup problem:**

```
Without warmup:
Step 0: Random weights, random gradients, LR = 3e-4 (high)
→ Massive parameter updates based on random noise
→ Parameters diverge
→ Loss explodes to NaN
→ Training fails!

With warmup:
Step 0: LR = 0 (no update)
Step 1000: LR = 3e-5 (tiny update)
Step 2000: LR = 1.5e-4 (moderate)
Step 4000: LR = 3e-4 (peak) ← Now model is stable enough
→ Gradual parameter changes
→ Loss decreases smoothly
```

**Why warmup is critical for LLMs:**

1. **Adam's moment estimates are biased at start:** m₀ = v₀ = 0, need time to accumulate
2. **LayerNorm statistics unstable initially:** Need steps to calibrate
3. **Random weights → random gradients:** High LR would cause chaotic updates
4. **Large batch sizes:** Gradient estimates noisy at first

**Common schedules:**

**1. Linear warmup + cosine decay (most popular):**
```python
def cosine_schedule(step, warmup_steps, max_steps, peak_lr, min_lr=0):
    if step < warmup_steps:
        # Linear warmup
        return peak_lr * step / warmup_steps
    else:
        # Cosine decay
        progress = (step - warmup_steps) / (max_steps - warmup_steps)
        return min_lr + 0.5 * (peak_lr - min_lr) * (1 + cos(π * progress))
```

**Visual:**
```
LR
│     ╭──────╮
│    ╱        ╲
│   ╱          ╲
│  ╱            ╲
│ ╱              ╲
│╱                ╲______
└──────────────────────── Steps
  warmup    peak    cosine decay
```

**2. Linear warmup + linear decay:**
```
LR
│     ╭────
│    ╱      ╲
│   ╱        ╲
│  ╱          ╲
│ ╱            ╲
│╱              ╲
└──────────────────── Steps
  warmup      linear decay
```

**3. Constant with warmup (simple but effective):**
```
LR
│     ╭──────────────
│    ╱
│   ╱
│  ╱
│ ╱
│╱
└──────────────────── Steps
  warmup   constant
```

**Typical LLM configurations:**

| Model | Warmup Steps | Schedule | Peak LR | Min LR |
|-------|------------|----------|---------|--------|
| GPT-3 | 375 (of 300B tokens) | Cosine | 6e-5 | 6e-6 |
| LLaMA | 2,000 | Cosine | 3e-4 | 3e-5 |
| Mistral | 1,000 | Cosine | 3e-4 | 3e-5 |
| BERT | 10,000 (of 1M steps) | Linear decay | 1e-4 | 0 |

**Why cosine is preferred:**
```
1. Smooth: No abrupt changes in learning rate
2. Long decay: Gradually refines model over many steps
3. Empirically best: Consistently outperforms linear decay
4. Minimum LR: Usually 10% of peak (e.g., 3e-5 min for 3e-4 peak)
```

---

### Q4: What is Mixed Precision Training and why do all LLMs use it?

**A:** Mixed precision uses both FP16 (or BF16) and FP32 during training to save memory and increase speed while maintaining accuracy.

**Full precision training (FP32):**
```
Each parameter: 32 bits = 4 bytes
7B model: 7B × 4 bytes = 28 GB (just for parameters!)

With optimizer states (AdamW):
- Parameters: 28 GB
- Gradients: 28 GB
- Momentum (m): 28 GB
- Variance (v): 28 GB
- Total: 112 GB!  (can't fit on single GPU)
```

**Mixed precision training:**
```
Parameters stored in FP32 (master copy): 28 GB
Forward/backward pass in FP16/BF16:      14 GB
Gradients in FP16: 14 GB

Total savings: ~50% memory reduction
Speed improvement: 2-3x (FP16 operations are faster on modern GPUs)
```

**How it works:**
```python
# Pseudocode for mixed precision training
for batch in dataloader:
    # 1. Copy FP32 weights to FP16
    model_fp16 = copy_to_fp16(model_fp32)
    
    # 2. Forward pass in FP16 (fast!)
    loss = model_fp16(batch)
    
    # 3. Scale loss to prevent gradient underflow
    scaled_loss = loss * loss_scale  # e.g., loss_scale = 65536
    
    # 4. Backward pass in FP16 (fast!)
    scaled_loss.backward()
    
    # 5. Unscale gradients
    gradients = gradients / loss_scale
    
    # 6. Update FP32 master weights (for accuracy)
    optimizer.step(model_fp32, gradients)
```

**FP16 vs BF16:**

```
FP16 (Float16):
Sign: 1 bit | Exponent: 5 bits | Mantissa: 10 bits
Range: ±65,504 | Precision: ~3.3 decimal digits
Problem: Small range → overflow/underflow risk

BF16 (BFloat16):
Sign: 1 bit | Exponent: 8 bits | Mantissa: 7 bits
Range: ±3.4×10³⁸ (same as FP32!) | Precision: ~2.4 decimal digits
Benefit: Same range as FP32, just less precision
```

**Why BF16 is preferred for LLMs:**

| Aspect | FP16 | BF16 |
|--------|------|------|
| **Range** | ±65,504 | ±3.4×10³⁸ |
| **Precision** | Higher (10-bit mantissa) | Lower (7-bit mantissa) |
| **Overflow risk** | High (need loss scaling) | Very low |
| **Loss scaling needed?** | Yes | Usually no |
| **Hardware** | All modern GPUs | A100+, H100, TPUs |
| **Used by** | Older models | LLaMA, GPT-4, Gemini |

**Loss scaling (for FP16):**

```python
# Problem: FP16 can't represent very small gradients
gradient = 0.00001  # In FP32: fine
gradient_fp16 = 0.0  # In FP16: rounded to zero! (underflow)

# Solution: Loss scaling
loss = loss * 65536  # Scale up
gradient = gradient * 65536  # Now 0.655, representable in FP16!

# After backward: unscale
gradient = gradient / 65536  # Back to true value
```

**PyTorch implementation:**
```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

for batch in dataloader:
    optimizer.zero_grad()
    
    # Forward pass in mixed precision
    with autocast(dtype=torch.bfloat16):
        output = model(batch)
        loss = criterion(output, targets)
    
    # Backward pass with scaling
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

---

### Q5: What is Data Parallelism vs Model Parallelism? How do you train models that don't fit on one GPU?

**A:** When models are too large for a single GPU, multiple GPUs must work together using parallelism strategies.

**Data Parallelism (DP):**
```
Model fits on one GPU, but want faster training

GPU 0: Full model copy | Batch 1 (samples 1-8)
GPU 1: Full model copy | Batch 2 (samples 9-16)
GPU 2: Full model copy | Batch 3 (samples 17-24)
GPU 3: Full model copy | Batch 4 (samples 25-32)
                    ↓
         All-reduce gradients (average across GPUs)
                    ↓
         Update all model copies with averaged gradient

Benefit: 4x throughput (4 GPUs = 4x more data per step)
Requirement: Model must fit on each GPU
```

**Distributed Data Parallel (DDP) - improved version:**
```python
# PyTorch DDP
import torch.distributed as dist

model = DDP(model, device_ids=[local_rank])
# Automatically handles gradient synchronization

# Each GPU processes different batch
for batch in local_dataloader:
    loss = model(batch)
    loss.backward()  # Gradients automatically synced!
    optimizer.step()
```

**Fully Sharded Data Parallel (FSDP):**
```
Problem: DDP requires full model on each GPU
Solution: Shard model parameters across GPUs

GPU 0: Parameters 1-N/4 + Batch 1
GPU 1: Parameters N/4-N/2 + Batch 2
GPU 2: Parameters N/2-3N/4 + Batch 3
GPU 3: Parameters 3N/4-N + Batch 4

During forward:
  All-gather parameters → compute → discard non-local params
During backward:
  All-gather parameters → compute gradients → reduce-scatter

Memory per GPU: ~1/4 of full model
Communication: Higher than DDP
```

**Model Parallelism (TP - Tensor Parallelism):**
```
Single layer is too large for one GPU

Example: Linear layer W [4096 × 16384]

GPU 0: W[:, 0:4096]      (first quarter of columns)
GPU 1: W[:, 4096:8192]   (second quarter)
GPU 2: W[:, 8192:12288]  (third quarter)
GPU 3: W[:, 12288:16384] (fourth quarter)

Forward:
  Each GPU computes partial output
  All-reduce to combine results

Benefit: Can handle layers larger than GPU memory
Cost: Requires communication for every layer
```

**Pipeline Parallelism (PP):**
```
Split model by LAYERS across GPUs

GPU 0: Layers 1-8
GPU 1: Layers 9-16
GPU 2: Layers 17-24
GPU 3: Layers 25-32

Forward: Data flows through GPU 0 → 1 → 2 → 3
Backward: Gradients flow 3 → 2 → 1 → 0

Problem: "Pipeline bubbles" (GPUs are idle while waiting)
Solution: Micro-batching (split batch into smaller pieces)
```

**Combined 3D Parallelism (used for largest models):**
```
GPT-3 (175B) training used all three:

Layer 1-12:  [GPU 0,1,2,3] (Tensor Parallel, 4-way)
Layer 13-24: [GPU 4,5,6,7] (Tensor Parallel, 4-way)
...
Pipeline Parallel: 8 stages
Data Parallel: 64 replicas

Total: 4 × 8 × 64 = 2,048 GPUs
```

**Comparison:**

| Strategy | When to Use | Memory Savings | Communication |
|----------|------------|----------------|---------------|
| **DDP** | Model fits on 1 GPU | None (copies model) | Low (gradient sync) |
| **FSDP** | Model ~fits with sharding | High (1/N per GPU) | Medium |
| **TP** | Single layers too large | High | High (every layer) |
| **PP** | Many layers, sequential | High | Medium (between stages) |
| **3D** | Massive models (100B+) | Maximum | High |

---

### Q6: What is Gradient Accumulation and how does it enable large effective batch sizes?

**A:** Gradient accumulation simulates large batch training by accumulating gradients over multiple forward-backward passes before updating weights.

**The problem:**
```
Desired batch size: 1024 samples
GPU memory: Fits only 4 samples

Without accumulation:
  batch_size = 4 → training is noisy, poor convergence

With accumulation (256 steps):
  4 samples × 256 accumulation steps = 1024 effective batch
```

**How it works:**
```python
accumulation_steps = 256
optimizer.zero_grad()

for i, batch in enumerate(dataloader):
    # Forward + backward (gradients accumulate!)
    loss = model(batch) / accumulation_steps  # Scale loss
    loss.backward()
    
    # Only update weights every N steps
    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

**Key insight - gradient equivalence:**
```
Mathematical proof:

Standard batch (size B):
  g = (1/B) ∑ᵢ ∇L(xᵢ)  # Average gradient over batch

Accumulated (K micro-batches of size b, where B = K×b):
  g_k = (1/b) ∑ᵢ ∇L(xᵢ)  # Gradient of micro-batch k
  g_accumulated = (1/K) ∑_k g_k = (1/B) ∑ᵢ ∇L(xᵢ)  # Same result!

Mathematically identical to large batch training!
```

**Why large batches matter for LLMs:**

```
Small batch (32):
- Noisy gradient estimates
- More steps needed
- But: good generalization (noise acts as regularizer)

Large batch (2048+):
- Accurate gradient estimates
- Fewer steps needed
- Better GPU utilization (more parallelism)
- Standard for LLM pre-training

Typical configurations:
GPT-3: ~3.2M tokens per batch
LLaMA: ~4M tokens per batch
```

---

### Q7: What is the Chinchilla scaling law and why did it change how we train LLMs?

**A:** The Chinchilla paper showed that most LLMs were undertrained - they needed more training data relative to their size.

**Before Chinchilla (2022):**

```
GPT-3 (175B params): trained on 300B tokens
Gopher (280B params): trained on 300B tokens

Philosophy: "Bigger model = better"
→ Make model as large as possible
→ Train on "enough" data (unclear how much)

Result: Models trained for <1 epoch on available data
```

**Chinchilla's discovery:**

**Optimal compute allocation:**
```
Given a fixed compute budget C:
Optimal model size N ∝ C^0.5
Optimal training tokens D ∝ C^0.5

Key ratio: D ≈ 20 × N (tokens ≈ 20 × parameters)

Example:
10B parameter model → need ~200B tokens
70B parameter model → need ~1.4T tokens
175B parameter model → need ~3.5T tokens (GPT-3 only used 300B!)
```

**The loss scaling law:**
```
L(N, D) = A/N^α + B/D^β + L_irreducible

where:
- N: number of parameters
- D: number of training tokens
- A, B: constants
- α ≈ 0.34, β ≈ 0.28
- L_irreducible: entropy of natural language (~1.69 nats)

This equation tells us exactly how performance improves with scale
```

**Chinchilla vs Gopher:**
```
Same compute budget:
Gopher: 280B params × 300B tokens = mediocre
Chinchilla: 70B params × 1.4T tokens = much better!

Results on benchmarks:
Chinchilla (70B): 67.5% on MMLU
Gopher (280B): 60.0% on MMLU ← WORSE despite 4x more params!

Chinchilla beat Gopher with 4x fewer parameters
because it was properly trained (sufficient tokens)
```

**Impact on the field:**
```
Before Chinchilla:                    After Chinchilla:
GPT-3 (175B, 300B tokens)           LLaMA (7B, 1T tokens)
Gopher (280B, 300B tokens)          LLaMA-2 (70B, 2T tokens)
MT-NLG (530B, 270B tokens)          Mistral (7B, ~1T tokens)

Shift from "scale up model" to "scale up data + train longer"
Smaller, better-trained models beat larger, undertrained ones
```

**Modern implications:**

1. **LLaMA's success:** 7B parameter model trained on 1T tokens outperforms GPT-3 (175B) on most benchmarks
2. **Data becomes bottleneck:** We may be running out of high-quality text data
3. **Cost efficiency:** Smaller, well-trained models cheaper to deploy
4. **Inference savings:** 70B model 4x cheaper to run than 280B

---

### Q8: What is Supervised Fine-Tuning (SFT) and how does it transform a base model into a helpful assistant?

**A:** SFT trains a pre-trained base model on curated (instruction, response) pairs to teach it to follow instructions.

**Before SFT (base model behavior):**
```
Human: "What is the capital of France?"
Base model: "What is the capital of Germany? What is the capital of Spain?
What is the capital of Italy?"

Why? Base model was trained to CONTINUE text, not ANSWER questions!
It sees the question as part of a document and generates similar questions.
```

**After SFT:**
```
Human: "What is the capital of France?"
SFT model: "The capital of France is Paris. It is located in the
north-central part of the country along the Seine River."

SFT taught the model: When given a question, provide an answer.
```

**SFT training process:**

```python
# 1. Prepare instruction-response dataset
dataset = [
    {
        "instruction": "What is the capital of France?",
        "response": "The capital of France is Paris."
    },
    {
        "instruction": "Write a Python function to sort a list.",
        "response": "def sort_list(lst):\n    return sorted(lst)"
    },
    # ... 10K - 100K examples
]

# 2. Format with chat template
formatted = f"""<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
{response}<|im_end|>"""

# 3. Train with standard cross-entropy loss
# IMPORTANT: Only compute loss on RESPONSE tokens!
loss = cross_entropy(
    model_predictions[response_start:response_end],
    actual_response_tokens[response_start:response_end]
)
# Instruction tokens are NOT trained on (just context)
```

**Key training details:**

```
Dataset size: 10K - 100K high-quality pairs
Learning rate: 2e-5 (10-100x lower than pre-training)
Epochs: 2-5 (very few!)
Batch size: 32-128
Training time: Hours, not months

Quality > Quantity:
- 10K excellent examples > 1M mediocre examples
- LIMA paper showed 1,000 carefully curated examples can suffice
```

**Popular SFT datasets:**

| Dataset | Size | Source | Quality |
|---------|------|--------|---------|
| **Alpaca** | 52K | GPT-3.5 generated | Moderate |
| **Dolly** | 15K | Human written (Databricks) | High |
| **OpenAssistant** | 66K | Community crowdsourced | Variable |
| **LIMA** | 1K | Expert curated | Very High |
| **ShareGPT** | 90K+ | Real ChatGPT conversations | High |
| **UltraChat** | 1.47M | Synthetic multi-turn | Moderate |

**Loss masking (crucial detail):**
```
Input: "<user>What is 2+2?</user><assistant>4</assistant>"

Naive: Compute loss on ALL tokens
Problem: Model wastes capacity learning to predict user messages

Correct: Only compute loss on ASSISTANT tokens
tokens:  [<user>] [What] [is] [2+2] [?] [</user>] [<assistant>] [4] [</assistant>]
loss:    [  0   ] [ 0  ] [0 ] [ 0 ] [0] [   0   ] [     0     ] [1] [    1      ]
                                                                   ↑
                                                     Only train on response!
```

---

### Q9: What is RLHF (Reinforcement Learning from Human Feedback) and how does it align models with human preferences?

**A:** RLHF trains a model to generate outputs that humans prefer, using a reward model learned from human preference data.

**The alignment problem:**
```
SFT model can follow instructions but may:
- Give plausible-sounding but wrong answers
- Generate harmful content when prompted
- Be verbose when brevity is preferred
- Ignore safety guidelines

RLHF teaches the model WHAT humans prefer:
- Correctness over confidence
- Safety over helpfulness
- Conciseness over verbosity
```

**RLHF Pipeline (3 steps):**

**Step 1: Collect human preference data**
```
For each prompt, generate multiple responses:

Prompt: "Explain black holes"
Response A: "A black hole is a region in space where gravity
             is so strong that nothing can escape from it."
Response B: "Black holes are cool. They eat stuff in space
             and are really really big."

Human annotator ranks: A > B (A is better)

Collect 50K - 500K preference pairs
```

**Step 2: Train a Reward Model (RM)**
```
Architecture: Same as base LLM but with scalar output head
Input: (prompt, response) pair
Output: Single scalar score

Training:
For preference pair (y_w, y_l) where y_w is preferred:
Loss = -log σ(r(x, y_w) - r(x, y_l))

where:
- r(x, y): reward score for prompt x and response y
- σ: sigmoid function
- y_w: winning (preferred) response
- y_l: losing response

This loss pushes:
r(x, y_w) > r(x, y_l) (preferred response gets higher score)
```

**Step 3: Optimize policy using PPO**
```
RL objective:
maximize E[r(x, y)] - β · KL(π_θ || π_ref)

where:
- r(x, y): reward from reward model
- π_θ: current policy (model being trained)
- π_ref: reference policy (SFT model, frozen)
- β: KL penalty coefficient
- KL divergence prevents model from diverging too far from SFT

PPO (Proximal Policy Optimization):
reward = reward_model(prompt, response)
kl_penalty = β * log(π_θ(response|prompt) / π_ref(response|prompt))
total_reward = reward - kl_penalty

# Update model to maximize total_reward using PPO
```

**The KL penalty is critical:**
```
Without KL penalty:
Model might find "reward hacking" strategies:
- Generate very long responses (seems thorough)
- Repeat key phrases (triggers reward model patterns)
- Output gibberish that tricks reward model

With KL penalty:
Model stays close to SFT behavior
Only makes targeted improvements
Prevents reward hacking
```

**RLHF vs SFT comparison:**

| Aspect | SFT | RLHF |
|--------|-----|------|
| **Learning signal** | Direct text supervision | Preference comparison |
| **Training cost** | Low ($100-$1K) | High ($10K-$100K) |
| **Data needed** | 10K-100K examples | 50K-500K preference pairs |
| **What it teaches** | How to respond | Which response is BETTER |
| **Stability** | Very stable | Can be unstable |
| **Result** | Follows instructions | Human-aligned behavior |

**InstructGPT results (OpenAI, 2022):**
```
1.3B InstructGPT (with RLHF) preferred over 175B GPT-3!
Human evaluators preferred RLHF model 85% of the time
Smaller model with alignment > larger model without
```

---

### Q10: What is DPO (Direct Preference Optimization) and why is it replacing RLHF?

**A:** DPO achieves the same result as RLHF but eliminates the need for a separate reward model and RL training, making it simpler and more stable.

**RLHF's complexity:**
```
RLHF Pipeline:
1. Train SFT model
2. Collect preference data
3. Train reward model ← Extra model!
4. Run PPO training ← Complex, unstable!

Three separate training runs
Two different models to maintain
PPO is notoriously difficult to tune
```

**DPO's insight:**
```
The optimal RLHF policy has a closed-form solution!

Under certain assumptions, the optimal policy π* satisfies:
r(x, y) = β · log[π*(y|x) / π_ref(y|x)] + constant

This means: The reward is implicitly defined by the policy itself!
No need for a separate reward model!
```

**DPO Loss Function:**
```
L_DPO = -E[log σ(β · log(π_θ(y_w|x) / π_ref(y_w|x)) 
                 - β · log(π_θ(y_l|x) / π_ref(y_l|x)))]

where:
- (x, y_w, y_l): prompt, preferred response, rejected response
- π_θ: model being trained
- π_ref: reference model (SFT, frozen)
- β: temperature parameter (controls deviation from reference)
- σ: sigmoid function
```

**Simplification in words:**
```
DPO encourages:
- Higher probability for preferred response (y_w)
- Lower probability for rejected response (y_l)
- Both relative to the reference model

It's just supervised learning on preference pairs!
No RL, no reward model, no PPO!
```

**DPO training:**
```python
# Much simpler than RLHF!
for prompt, chosen, rejected in preference_data:
    # Log probabilities from current model
    log_prob_chosen = model.log_prob(chosen | prompt)
    log_prob_rejected = model.log_prob(rejected | prompt)
    
    # Log probabilities from reference model (frozen)
    ref_log_prob_chosen = ref_model.log_prob(chosen | prompt)
    ref_log_prob_rejected = ref_model.log_prob(rejected | prompt)
    
    # DPO loss
    chosen_reward = beta * (log_prob_chosen - ref_log_prob_chosen)
    rejected_reward = beta * (log_prob_rejected - ref_log_prob_rejected)
    
    loss = -log(sigmoid(chosen_reward - rejected_reward))
    loss.backward()
    optimizer.step()
```

**DPO vs RLHF comparison:**

| Aspect | RLHF | DPO |
|--------|------|-----|
| **Components** | 3 (SFT + RM + PPO) | 1 (direct optimization) |
| **Reward model** | Required | Not needed |
| **RL training** | Yes (PPO, complex) | No (supervised learning) |
| **Stability** | Tricky to tune | Very stable |
| **Memory** | High (2+ models in memory) | Lower (1 model + reference) |
| **Implementation** | 1000+ lines | ~50 lines |
| **Performance** | Excellent | Comparable or better |
| **Training time** | Longer | Shorter |
| **Hyperparameters** | Many (PPO, KL, reward) | Few (β, learning rate) |

**Modern variants:**

```
IPO (Identity Preference Optimization):
- Even simpler loss function
- Removes sigmoid: L = (log_ratio_w - log_ratio_l - 1/β)²

KTO (Kahneman-Tversky Optimization):
- Doesn't need paired preferences!
- Just needs: "is this response good or bad?"
- Loss function inspired by prospect theory

ORPO (Odds Ratio Preference Optimization):
- Combines SFT and alignment in one step
- No reference model needed
```

**The trend:**
- 2022: RLHF is standard (InstructGPT)
- 2023: DPO gains traction (simpler, similar performance)
- 2024-2025: DPO variants dominate (KTO, ORPO, SimPO)
- 2026: Most alignment done with DPO family

---

### Q11: What is Quantization and why does it matter for LLM deployment?

**A:** Quantization reduces the precision of model weights from FP32/FP16 to INT8/INT4, dramatically reducing memory and compute costs.

**The memory problem:**
```
LLaMA-70B in different precisions:
FP32: 70B × 4 bytes = 280 GB
FP16: 70B × 2 bytes = 140 GB
INT8: 70B × 1 byte = 70 GB
INT4: 70B × 0.5 bytes = 35 GB ← Fits on single GPU!

Consumer GPU (RTX 4090): 24 GB VRAM
INT4 LLaMA-70B: 35 GB (fits on 2 consumer GPUs!)
```

**Types of quantization:**

**1. Post-Training Quantization (PTQ):**
```
Train model normally in FP16
After training: Convert weights to INT8/INT4

Simple formula:
q = round((w - min) / (max - min) × (2^bits - 1))
dequantize: w ≈ q × (max - min) / (2^bits - 1) + min

No re-training needed!
Can lose accuracy, especially at INT4
```

**2. Quantization-Aware Training (QAT):**
```
During training: Simulate quantization effects
Model learns to be robust to quantization noise
After training: Quantize for real

Better accuracy than PTQ
But requires re-training (expensive)
```

**3. GPTQ (GPT Quantization):**
```
Layer-by-layer quantization
For each layer, find optimal INT4 weights that minimize:
||Wx - Q(W)x||²

Uses Hessian information for optimal rounding
Result: Better than naive rounding
```

**4. GGUF/GGML (llama.cpp format):**
```
Multiple quantization schemes within same model:
- Important layers: Higher precision (Q8)
- Less important layers: Lower precision (Q4)
- Mixed quantization for optimal quality/size trade-off

Variant names: Q4_0, Q4_K_M, Q5_K_M, Q8_0, etc.
```

**Quality comparison:**

| Precision | Memory | Speed | Quality Loss |
|-----------|--------|-------|-------------|
| **FP16** | 100% (baseline) | 100% | 0% |
| **INT8** | 50% | 150-200% | 0.1-0.5% |
| **INT4 (GPTQ)** | 25% | 200-300% | 1-3% |
| **INT4 (GGML Q4_K_M)** | 25% | 200-300% | 0.5-2% |
| **INT3** | 19% | 250-350% | 3-8% |
| **INT2** | 12.5% | 300%+ | 10-30% (unusable) |

**Sweet spot: INT4 quantization** gives 4x compression with minimal quality loss.

---

### Q12: What are the key pre-training datasets and how are they curated?

**A:** The quality of pre-training data is as important as model architecture. Data curation involves massive filtering and deduplication.

**Major pre-training datasets:**

| Dataset | Size | Source | Used By |
|---------|------|--------|---------|
| **Common Crawl** | Petabytes (raw) | Web scraping | Most LLMs (filtered) |
| **The Pile** | 800GB (text) | 22 diverse sources | GPT-NeoX, Pythia |
| **RedPajama** | 1.2T tokens | Open recreation of LLaMA data | RedPajama models |
| **RefinedWeb** | 5T tokens | High-quality filtered CC | Falcon |
| **FineWeb** | 15T tokens | HuggingFace filtered CC | Open models |

**Data cleaning pipeline:**

```
Raw Common Crawl: ~250B pages
        ↓
Step 1: Language detection (keep English) → ~100B pages
        ↓
Step 2: Quality filtering (perplexity, classifier) → ~30B pages
        ↓
Step 3: Deduplication (MinHash, exact) → ~15B pages
        ↓
Step 4: Content filtering (PII, toxic, NSFW) → ~10B pages
        ↓
Step 5: Domain filtering (keep diverse domains) → ~5B pages
        ↓
Final: ~1-5T tokens of clean, high-quality text
```

**Quality filtering methods:**

**1. Perplexity filtering:**
```python
# Train small language model on high-quality text (Wikipedia)
# Score all documents by perplexity
# Keep documents with low perplexity (natural language)
# Remove high perplexity (garbled, generated, spam)

threshold = 500  # Perplexity threshold
filtered = [doc for doc in corpus if model.perplexity(doc) < threshold]
```

**2. Classifier-based filtering:**
```python
# Train classifier: Wikipedia/Books (positive) vs random web (negative)
# Keep documents that classifier scores as "high quality"
quality_score = classifier(document)
keep = quality_score > 0.5
```

**3. Deduplication (critical!):**
```
Without deduplication:
- Same Wikipedia article appears 100 times
- Model memorizes instead of learning
- Training efficiency drops

MinHash deduplication:
- Convert documents to sets of n-grams
- Hash and compare for similarity
- Remove near-duplicates (Jaccard > 0.8)

LLaMA data: Aggressive dedup reduced dataset 30-50%
```

**Data mix (proportions matter!):**

**LLaMA data mix:**
```
CommonCrawl (filtered): 67% (general knowledge)
C4: 15% (cleaned web)
GitHub: 4.5% (code)
Wikipedia: 4.5% (factual knowledge)
Books: 4.5% (long-form text, reasoning)
ArXiv: 2.5% (scientific knowledge)
StackExchange: 2% (Q&A format)
```

**Why code data improves reasoning:**
```
Models trained with code data perform better on:
- Mathematical reasoning
- Logical problems
- Multi-step planning

Why? Code requires:
- Precise logic
- Variable tracking
- Sequential reasoning
- Conditional thinking

Including 5-15% code data improves ALL tasks
```

---

**End of Phase 5 Q&A**

*This completes the comprehensive Q&A for Phase 5: The LLM Training Pipeline, covering pre-training, AdamW, learning rate schedules, mixed precision, parallelism strategies, gradient accumulation, Chinchilla scaling laws, SFT, RLHF, DPO, quantization, and dataset curation.*

*Next: Phase 7 - Applied LLM Systems*
