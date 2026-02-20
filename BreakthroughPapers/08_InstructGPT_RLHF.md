# Training Language Models to Follow Instructions with Human Feedback (InstructGPT, 2022)

**Authors:** Long Ouyang, Jeff Wu, Xu Jiang, et al.

**Institution:** OpenAI

**Paper Link:** https://arxiv.org/abs/2203.02155

**The Alignment Paper:** Introduced RLHF (Reinforcement Learning from Human Feedback) for aligning LLMs with human intent. Directly led to ChatGPT.

---

## Core Innovation

InstructGPT showed that a small model (1.3B) aligned with RLHF is preferred by humans over a 100x larger unaligned model (175B GPT-3). Alignment matters more than scale for user satisfaction.

**The misalignment problem:**
```
User: "Explain quantum computing simply"
GPT-3 (175B, no alignment): 
  "Quantum computing quantum computing is a type of 
   computation that harnesses quantum mechanical phenomena
   such as superposition and entanglement to process 
   information in ways that classical computers cannot..."
  → Verbose, repetitive, doesn't follow intent well

InstructGPT (1.3B, with RLHF):
  "Quantum computing uses the weird rules of quantum physics
   to solve problems much faster than normal computers. 
   Think of it like checking all possible answers at once 
   instead of one at a time."
  → Concise, follows instruction, actually simple
```

---

## Three-Step Training Pipeline

### Step 1: Supervised Fine-Tuning (SFT)

```
Data: ~13,000 human-written (prompt, response) pairs

Sources:
- Labeler-written prompts: ~13K
- API user prompts (with consent): ~31K

Example:
Prompt: "Write a short poem about a cat"
Response: (human-written high-quality poem)

Training:
- Fine-tune GPT-3 on these pairs
- Standard cross-entropy loss
- 16 epochs (small dataset → overfit is okay)
- LR: 2e-5, cosine decay
```

### Step 2: Reward Model (RM) Training

```
For each prompt, generate K completions (K=4 to K=9)
Human ranker orders them from best to worst

Example:
Prompt: "Explain gravity"
Response A: [detailed, accurate explanation] → Rank 1 (best)
Response B: [accurate but verbose] → Rank 2
Response C: [partially wrong] → Rank 3
Response D: [harmful/unhelpful] → Rank 4 (worst)

Convert rankings to pairwise comparisons:
(A > B), (A > C), (A > D), (B > C), (B > D), (C > D)
From K responses: K(K-1)/2 pairs = 6 pairs for K=4
```

**Reward Model Architecture:**
```
Same as GPT-3 but:
- Remove final unembedding layer
- Add linear layer → scalar output

Input: (prompt, response) → Output: scalar reward r

Training loss (Bradley-Terry model):
L_RM = -E[log σ(r(x, y_w) - r(x, y_l))]

Where:
- y_w: preferred response
- y_l: rejected response
- σ: sigmoid function
- Pushes r(preferred) > r(rejected)
```

**Key training detail:**
```
Comparisons from same prompt in same batch
This reduces variance and improves stability

Each prompt contributes C(K,2) comparisons
K=9 → 36 comparisons from one labeling session!
Much more efficient than binary rating
```

### Step 3: RL Fine-Tuning (PPO)

```
Objective:
max E[r(x, y)] - β · KL[π_θ || π_SFT]

Where:
- r(x, y): reward model score
- π_θ: policy being optimized (current model)
- π_SFT: reference policy (SFT model, frozen)
- β: KL penalty coefficient
- KL divergence: prevents model from deviating too far
```

**PPO Update Rule:**
```
For each (prompt, response):

1. Generate response y ~ π_θ(·|x)
2. Compute reward: R = r_RM(x, y) - β · log(π_θ(y|x)/π_SFT(y|x))
3. Compute advantage estimates using GAE
4. Update policy using clipped objective:

L_PPO = min(
    ratio × Advantage,
    clip(ratio, 1-ε, 1+ε) × Advantage
)

Where ratio = π_θ(y|x) / π_θ_old(y|x)
Clipping prevents too-large policy updates
```

**PPO + Pretraining mix:**
```
Final objective:
L = L_PPO + γ · L_pretrain

Where L_pretrain = standard language modeling loss on pretraining data

This "PPO-ptx" variant prevents catastrophic forgetting
γ chosen to balance alignment with language ability
```

---

## Data Details

**Prompt categories:**
```
Generation (45.6%): "Write a story about..."
Open QA (12.4%): "What is the capital of..."
Brainstorming (11.2%): "List ways to..."
Chat (8.4%): Conversational exchanges
Rewrite (6.6%): "Rewrite this more formally..."
Summarization (4.2%): "Summarize this article..."
Classification (3.5%): "Is this positive or negative?"
Other (8.1%): Various
```

**Human labeler criteria:**
```
1. Helpfulness: Does the response help the user?
2. Truthfulness: Is the information accurate?
3. Harmlessness: Is the response safe?

Priority order: Harmless > Truthful > Helpful
(Safety trumps usefulness)
```

---

## Results

### Human Preference Evaluation

```
Model comparison (human evaluators):

GPT-3 175B (no alignment):     Baseline
SFT 1.3B:                      Preferred over GPT-3 175B
InstructGPT 1.3B (RLHF):      Preferred over SFT 1.3B
InstructGPT 175B (RLHF):      Strongly preferred over all

Key result:
InstructGPT 1.3B > GPT-3 175B (85% of the time!)
A 100x smaller model beats the giant when properly aligned
```

### Truthfulness (TruthfulQA)

```
GPT-3 175B: 22% truthful
InstructGPT 175B: 34% truthful (+12)
PPO-ptx 175B: 41% truthful (+19)

Still not great, but significant improvement
RLHF reduces hallucination tendency
```

### Toxicity Reduction

```
Toxic output generation:
GPT-3: High toxicity when prompted
InstructGPT: 25% less toxic outputs
Particularly effective for explicit content reduction
```

### Benchmark Regressions

```
InstructGPT slightly worse on some benchmarks:
- Drop in performance on SQuAD (-1.5 F1)
- Slight regression on some GLUE tasks
- Known as "alignment tax"

But PPO-ptx (with pretraining mix) reduces regression
Trade-off: Slightly less raw knowledge, much better behavior
```

---

## Impact & Legacy

1. **Directly led to ChatGPT** - InstructGPT → ChatGPT (Nov 2022)
2. **Proved alignment > scale** - 1.3B aligned beats 175B unaligned
3. **RLHF became standard** - adopted by Anthropic, Google, Meta
4. **Human feedback pipeline** - established standard methodology
5. **Safety priority** - harmless > truthful > helpful hierarchy
6. **Launched alignment research** as a practical field
7. **Inspired DPO** - simpler alternatives to RLHF pipeline

---

## 15-Point Quick Summary

1. **Three-step pipeline** - SFT → Reward Model → PPO
2. **1.3B aligned > 175B unaligned** in human preference
3. **13K human demonstrations** for SFT, 33K comparisons for RM
4. **RLHF with PPO** to optimize for human preferences
5. **Bradley-Terry reward model** learns to score responses
6. **KL penalty** prevents policy from diverging from SFT
7. **PPO-ptx** adds pretraining loss to prevent forgetting
8. **85% human preference** rate over GPT-3 175B
9. **25% reduction** in toxic outputs
10. **+19% truthfulness** on TruthfulQA
11. **Harmless > Truthful > Helpful** priority ordering
12. **Mild alignment tax** - slight benchmark regression
13. **Ranking-based labeling** - K responses ranked, C(K,2) pairs
14. **Directly became ChatGPT** (November 2022)
15. **Established RLHF** as the standard alignment technique
