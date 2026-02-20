# Direct Preference Optimization (DPO, 2023)

**Authors:** Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, Chelsea Finn

**Institution:** Stanford University

**Paper Link:** https://arxiv.org/abs/2305.18290

**The Simplification Paper:** Eliminated the need for reward models and RL in alignment, replacing complex RLHF with simple supervised learning on preference pairs.

---

## Core Innovation

DPO shows that the RLHF objective has a closed-form optimal solution, allowing direct optimization of preferences without a separate reward model or PPO training.

**RLHF pipeline (complex):**
```
Step 1: Train SFT model
Step 2: Train reward model on preferences  ← Eliminated
Step 3: Train policy with PPO using RM     ← Eliminated
```

**DPO pipeline (simple):**
```
Step 1: Train SFT model
Step 2: Optimize directly on preference pairs ← Just supervised learning!
```

---

## Mathematical Formulations

### 1. The RLHF Objective

```
Standard RLHF maximizes:
max_π E_{x~D, y~π(·|x)}[r(x,y)] - β·KL[π(·|x) || π_ref(·|x)]

Where:
- π: policy to optimize
- π_ref: reference policy (SFT model)
- r(x,y): learned reward function
- β: KL penalty coefficient
```

### 2. Closed-Form Solution

```
The optimal policy π* for the RLHF objective is:

π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp(r(x,y)/β)

Where Z(x) = Σ_y π_ref(y|x) · exp(r(x,y)/β) is the partition function

Rearranging for the reward:
r(x,y) = β · log(π*(y|x) / π_ref(y|x)) + β·log Z(x)

Key insight: The reward is implicitly defined by the policy!
```

### 3. The DPO Loss Function

```
Substituting the reward into the Bradley-Terry preference model:

P(y_w > y_l | x) = σ(r(x,y_w) - r(x,y_l))

The Z(x) terms cancel out! We get:

P(y_w > y_l | x) = σ(β·log[π_θ(y_w|x)/π_ref(y_w|x)] - β·log[π_θ(y_l|x)/π_ref(y_l|x)])

DPO Loss:
L_DPO(π_θ; π_ref) = -E_{(x,y_w,y_l)~D} [log σ(β · (log π_θ(y_w|x)/π_ref(y_w|x) - log π_θ(y_l|x)/π_ref(y_l|x)))]
```

### 4. Gradient Analysis

```
∇L_DPO = -β · E[σ(r̂_l - r̂_w) · (∇log π_θ(y_w|x) - ∇log π_θ(y_l|x))]

Where r̂ = β·log(π_θ/π_ref) is the implicit reward

Interpretation:
- σ(r̂_l - r̂_w): How wrong the model currently is
  - Large when model incorrectly prefers y_l over y_w
  - Small when model already prefers y_w (correct)
- ∇log π_θ(y_w|x): Increase probability of preferred response
- -∇log π_θ(y_l|x): Decrease probability of rejected response

Self-weighting: Harder examples get larger gradients!
```

---

## Training Details

```python
# DPO training pseudocode
for prompt, chosen, rejected in preference_data:
    # Forward pass through policy model
    log_p_chosen = model.log_prob(chosen | prompt)
    log_p_rejected = model.log_prob(rejected | prompt)
    
    # Forward pass through reference model (frozen)
    with torch.no_grad():
        ref_log_p_chosen = ref_model.log_prob(chosen | prompt)
        ref_log_p_rejected = ref_model.log_prob(rejected | prompt)
    
    # Compute log ratios
    chosen_ratio = log_p_chosen - ref_log_p_chosen
    rejected_ratio = log_p_rejected - ref_log_p_rejected
    
    # DPO loss
    loss = -F.logsigmoid(beta * (chosen_ratio - rejected_ratio))
    loss.mean().backward()
    optimizer.step()
```

**Hyperparameters:**
```
β (beta): 0.1 - 0.5 (controls deviation from reference)
  - Low β: Allow large policy changes
  - High β: Stay close to reference

Learning rate: 1e-6 to 5e-6 (very low)
Epochs: 1-3
Batch size: 32-128
```

---

## Results

### Controlled Sentiment Generation

```
DPO vs RLHF (PPO) on IMDb sentiment:
PPO: 74.5% positive sentiment (reward: 2.8)
DPO: 76.2% positive sentiment (reward: 3.1)
DPO matches or slightly beats PPO!
```

### Summarization (TL;DR)

```
Win rate vs human reference:
SFT: 24%
PPO: 57%
DPO: 61% ← Best!

DPO outperforms PPO despite being much simpler
```

### Conversational AI (Anthropic HH dataset)

```
Win rate vs reference:
SFT: 33%
PPO: 49%
Best-of-N (reward model): 52%
DPO: 53% ← Best again!
```

### Training Efficiency

```
RLHF (PPO):
- 3 models in memory (policy, reference, reward)
- Reward model training: hours
- PPO training: hours with many hyperparameters
- Total: 10-50 GPU-hours

DPO:
- 2 models in memory (policy, reference)
- No reward model training
- Simple supervised training: 1-5 hours
- Total: 2-10 GPU-hours

5-10× more efficient!
```

---

## DPO Variants

```
IPO (Identity Preference Optimization):
L_IPO = (log π_θ(y_w)/π_ref(y_w) - log π_θ(y_l)/π_ref(y_l) - 1/(2β))²
Simpler, avoids edge cases of DPO

KTO (Kahneman-Tversky Optimization):
Doesn't need preference pairs!
Just needs: (prompt, response, good/bad label)
Inspired by prospect theory

SimPO (Simple Preference Optimization):
Removes reference model entirely
Uses response length normalization
Even simpler than DPO

ORPO (Odds Ratio Preference Optimization):
Combines SFT and DPO in a single training step
No reference model, no separate SFT phase
```

---

## 15-Point Quick Summary

1. **Eliminates reward model and RL** from alignment pipeline
2. **Closed-form solution** to RLHF objective → supervised learning
3. **Loss: -log σ(β·(log_ratio_w - log_ratio_l))** — simple and elegant
4. **Matches or beats PPO** on sentiment, summarization, chat
5. **5-10× more efficient** than RLHF (fewer GPU-hours)
6. **Only 2 models in memory** (policy + reference) vs 3 for RLHF
7. **β controls deviation** from reference policy
8. **Self-weighting gradients** — harder examples get more weight
9. **Partition function Z(x) cancels** — no normalization needed
10. **Works with same preference data** as RLHF
11. **Spawned IPO, KTO, SimPO, ORPO** — family of simpler variants
12. **Industry adoption** — used by many LLM labs (2024+)
13. **Reference model is frozen SFT** — never updated
14. **Very low learning rates** (1e-6 to 5e-6) needed
15. **Most impactful alignment paper** since InstructGPT
