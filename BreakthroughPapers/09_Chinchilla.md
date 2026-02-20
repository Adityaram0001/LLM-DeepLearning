# Training Compute-Optimal Large Language Models (Chinchilla, 2022)

**Authors:** Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, et al.

**Institution:** DeepMind

**Paper Link:** https://arxiv.org/abs/2203.15556

**The Scaling Law Paper:** Proved most LLMs were undertrained — for a given compute budget, you should train a smaller model on more data rather than a larger model on less data.

---

## Core Innovation

Chinchilla demonstrated that the optimal allocation of compute is approximately equal between model size and training data. The prevailing approach of building ever-larger models was suboptimal — models should be trained on ~20× more tokens than they have parameters.

---

## Mathematical Formulations

### 1. The Scaling Law

```
Loss as a function of model parameters N and training tokens D:

L(N, D) = E + A/N^α + B/D^β

Where:
- E ≈ 1.69 nats: irreducible entropy of natural language
- A ≈ 406.4, α ≈ 0.34
- B ≈ 410.7, β ≈ 0.28

This separates loss into three components:
1. E: Fundamental unpredictability of language (can't improve)
2. A/N^α: Error from limited model capacity (improve with bigger N)
3. B/D^β: Error from limited data (improve with more D)
```

### 2. Compute-Optimal Allocation

```
For fixed compute budget C ≈ 6ND (FLOPs):

Optimal model size: N_opt ∝ C^a, where a ≈ 0.50
Optimal tokens:     D_opt ∝ C^b, where b ≈ 0.50

Key ratio: D_opt ≈ 20 × N_opt

"For every parameter, train on 20 tokens"
```

### 3. Comparison with Previous Scaling Laws (Kaplan et al.)

```
Kaplan et al. (2020):
N_opt ∝ C^0.73 → Favor larger models
D_opt ∝ C^0.27 → Data is secondary

Chinchilla (2022):
N_opt ∝ C^0.50 → Balance model and data equally
D_opt ∝ C^0.50 → Data is just as important!

Key difference: Kaplan trained for a fixed number of steps
Chinchilla varied both model size AND training steps
→ Kaplan's result was an artifact of their experimental design
```

---

## Experimental Design

**Three independent approaches (all agreed!):**

**Approach 1: Fix compute, vary model size**
```
For 9 different compute budgets (6×10¹⁸ to 10²¹ FLOPs):
- Train 67 models of different sizes
- Each model gets equal compute
- Find the size that minimizes loss

Result: Optimal model size scales as C^0.50
```

**Approach 2: IsoFLOP profiles**
```
Train families of models with the same FLOPs:
- 9 different FLOP budgets
- Models from 70M to 10B parameters
- Each trained to equal compute

Plot loss vs model size for each FLOP level
Find minimum of each curve → optimal N for each C
```

**Approach 3: Fit parametric loss function**
```
Use all 400+ trained models to fit:
L(N, D) = E + A/N^α + B/D^β

Then optimize analytically for any compute budget
Get closed-form solution for N_opt(C) and D_opt(C)
```

---

## Key Results

### Chinchilla vs Gopher (DeepMind's previous flagship)

```
Same compute budget (~5.76 × 10²³ FLOPs):

Gopher:      280B params, 300B tokens (1.07× ratio)
Chinchilla:  70B params, 1.4T tokens (20× ratio)

Results:
                  Gopher (280B)    Chinchilla (70B)
MMLU:             60.0%            67.5% (+7.5!)
HellaSwag:        79.2%            80.8% (+1.6)
PIQA:             81.8%            81.8% (=)
BoolQ:            79.3%            83.7% (+4.4)
TruthfulQA:       29.5%            43.6% (+14.1!)
HumanEval:        —                31.7%

Chinchilla crushes Gopher with 4× fewer parameters!
4× cheaper to serve, 4× faster inference
```

### Comparison with Other Over-Sized Models

```
Model          Params    Tokens    Ratio(T/P)   Optimal?
GPT-3          175B      300B      1.7×          Very undertrained
Gopher         280B      300B      1.1×          Severely undertrained  
MT-NLG         530B      270B      0.5×          Extremely undertrained
Chinchilla     70B       1,400B    20×           Compute-optimal ✓
LLaMA (later)  7B        1,000B    143×          Over-trained (intentionally)
```

---

## Infrastructure Implications

```
Inference cost:
Gopher (280B): Cost X per query
Chinchilla (70B): Cost X/4 per query (same quality, 4× cheaper!)

Memory:
Gopher: 560 GB (FP16)
Chinchilla: 140 GB (FP16, fits on 2 A100s)

Chinchilla is better AND cheaper to deploy
The only "cost" is training on more data (energy)
```

---

## Impact & Legacy

1. **Changed how the field trains LLMs** — data-centric, not model-centric
2. **LLaMA trained Chinchilla-optimally** — 7B on 1T tokens
3. **Data quality became paramount** — can't just scale models
4. **"Chinchilla-optimal" became standard term** in the field
5. **Data wall problem** — may run out of high-quality text
6. **Efficient inference** — smaller, well-trained models preferred
7. **Over-training trend** — some labs intentionally train beyond Chinchilla-optimal for faster inference

---

## 15-Point Quick Summary

1. **20× ratio** — optimal training uses 20 tokens per parameter
2. **L(N,D) = E + A/N^α + B/D^β** — parametric scaling law
3. **N_opt ∝ C^0.5, D_opt ∝ C^0.5** — equal allocation to model and data
4. **Chinchilla 70B beats Gopher 280B** with same compute budget
5. **+7.5% on MMLU** (67.5% vs 60.0%) with 4× fewer params
6. **4× cheaper inference** due to smaller model
7. **Three independent methods** all agree on scaling law
8. **67+ models trained** to establish scaling curves
9. **Previous models severely undertrained** (GPT-3: 1.7× ratio vs optimal 20×)
10. **Overturned Kaplan scaling** — data matters as much as model size
11. **Directly inspired LLaMA** — Meta followed Chinchilla recipe
12. **Data becomes bottleneck** — may run out of quality text
13. **"Chinchilla-optimal"** became standard vocabulary
14. **Training cost same** but inference cost 4× cheaper
15. **Most influential scaling paper** — reshaped entire field's approach
