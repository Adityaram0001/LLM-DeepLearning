# Scaling Laws for Neural Language Models (2020)

**Authors:** Jared Kaplan, Sam McCandlish, Tom Henighan, et al.

**Institution:** Johns Hopkins / OpenAI

**Paper Link:** https://arxiv.org/abs/2001.08361

**The Prediction Paper:** Demonstrated that LLM performance follows precise mathematical power laws with model size, data, and compute — enabling prediction of performance before training.

---

## Core Innovation

Loss follows simple, predictable power laws across 7+ orders of magnitude. This allows predicting the performance of models 10-1000× larger without training them.

---

## Mathematical Formulations

### 1. Single-Variable Scaling Laws

```
Loss vs Parameters (fixed data, fixed compute):
L(N) = (Nc/N)^αN,     αN ≈ 0.076

Loss vs Data (fixed model, fixed compute):
L(D) = (Dc/D)^αD,     αD ≈ 0.095

Loss vs Compute (optimally allocated):
L(C) = (Cc/C)^αC,     αC ≈ 0.050

Where Nc, Dc, Cc are fitted constants
```

### 2. Combined Scaling Law

```
L(N, D) = [(Nc/N)^(αN/αD) + Dc/D]^αD

Decomposes loss into:
1. Model capacity limitation: (Nc/N)^αN
2. Data limitation: (Dc/D)^αD

Both contribute independently
Compute budget C ≈ 6ND determines allocation
```

### 3. Key Findings

```
1. Performance is a smooth power law:
   - No phase transitions or sudden jumps
   - Predictable across orders of magnitude
   
2. Model shape doesn't matter much:
   - Depth vs width trade-off: ~3% difference
   - As long as total params N is the same, performance is similar
   
3. Overfitting threshold:
   D_critical ≈ N^0.74
   If D < D_critical: model is overfitting
   If D > D_critical: model is underfitting on data
   
4. Compute-optimal allocation (Kaplan version):
   N_opt ∝ C^0.73, D_opt ∝ C^0.27
   (Later revised by Chinchilla to 0.50/0.50)
```

---

## Impact

- **Motivated GPT-3** — showed bigger would be predictably better
- **Made training investment justifiable** — predict returns before spending
- **Later refined by Chinchilla** — corrected the data allocation
- **Foundation for all scaling research** since 2020

---

## 10-Point Quick Summary

1. **Power law relationships** L(N), L(D), L(C) hold across 7 orders of magnitude
2. **αN ≈ 0.076** — loss scales with parameters
3. **αD ≈ 0.095** — loss scales with data
4. **αC ≈ 0.050** — loss scales with compute
5. **Model architecture matters less** than total parameters
6. **Smooth, predictable** — no sudden capability jumps (in loss)
7. **Motivated billion-parameter scale** — justified GPT-3 investment
8. **Overfitting threshold** at D ≈ N^0.74
9. **Later corrected by Chinchilla** — data more important than Kaplan suggested
10. **Foundation of modern LLM planning** — all labs use scaling laws
