# Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (2022)

**Authors:** Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed Chi, Quoc Le, Denny Zhou

**Institution:** Google Brain

**Paper Link:** https://arxiv.org/abs/2201.11903

**The Reasoning Paper:** Showed that simply adding "Let's think step by step" or providing worked examples dramatically improves LLM reasoning.

---

## Core Innovation

Chain-of-Thought (CoT) prompting makes LLMs generate intermediate reasoning steps before producing the final answer. This simple change transforms LLM reasoning capabilities, especially for math, logic, and multi-step problems.

**Standard prompting:**
```
Q: Roger has 5 tennis balls. He buys 2 cans. Each can has 3 balls. 
   How many tennis balls does he now have?
A: 11 ← Model just outputs answer (often wrong for harder problems)
```

**CoT prompting:**
```
Q: Roger has 5 tennis balls. He buys 2 cans. Each can has 3 balls.
   How many tennis balls does he now have?
A: Roger started with 5 balls.        ← Step 1
   2 cans × 3 balls/can = 6 balls.    ← Step 2
   5 + 6 = 11 balls.                  ← Step 3
   The answer is 11.                   ← Final answer
```

---

## Types of Chain-of-Thought

### 1. Few-Shot CoT (manual exemplars)

```
Provide worked examples in the prompt:

Q: A restaurant had 9 customers. 5 left and 4 arrived. How many now?
A: The restaurant started with 9 customers. 5 left, so 9 - 5 = 4.
   Then 4 arrived, so 4 + 4 = 8. The answer is 8.

Q: [Your actual question here]
A: [Model generates step-by-step reasoning]
```

### 2. Zero-Shot CoT (Kojima et al., 2022)

```
Just add "Let's think step by step" to any prompt:

Q: If a train travels 60 mph for 2.5 hours, how far does it go?
A: Let's think step by step.
   Distance = Speed × Time
   Distance = 60 mph × 2.5 hours
   Distance = 150 miles
   The answer is 150 miles.

No examples needed! Just the magic phrase.
```

---

## Mathematical Analysis

### Why CoT Works

```
Standard prompting requires single-step mapping:
P(answer | question) = one forward pass

CoT decomposes into sequential steps:
P(answer | question) = P(s₁|q) × P(s₂|q,s₁) × ... × P(answer|q,s₁,...,sₙ)

Each step is simpler:
- "5 + 6 = ?" is easy for the model
- "Complex word problem → number" is hard for the model
- CoT breaks the hard problem into easy steps
```

### Computational Perspective

```
Transformer with L layers can compute at most L sequential operations
A 96-layer model gets 96 "thinking steps" in standard mode

CoT gives the model EXTRA computation:
- Each generated token is an additional forward pass
- 100 reasoning tokens = 100 extra forward passes = 100L operations
- Model is effectively "deeper" during reasoning

This is why CoT helps:
More compute per problem → better answers
```

---

## Results

### GSM8K (Grade School Math, 8,500 problems)

```
Standard prompting:
PaLM 540B: 17.9% ← Barely better than random!
GPT-3 175B: 19.7%

Chain-of-Thought prompting:
PaLM 540B: 56.9% (+39.0!) ← Massive improvement
GPT-3 175B: 46.9% (+27.2!)
Codex 175B: 63.1%

For comparison:
Fine-tuned SOTA: 55.0%
CoT SURPASSES fine-tuned models without any training!
```

### MATH (Competition math, 12,500 problems)

```
Standard: PaLM 540B → 8.8%
CoT: PaLM 540B → 17.0% (+8.2)
Minerva (fine-tuned): 50.3%

Harder problems benefit even more from CoT
```

### Commonsense Reasoning

```
StrategyQA:
Standard: 73.4%
CoT: 77.8% (+4.4)

Sports Understanding:
Standard: 91.4%
CoT: 95.4% (+4.0)

Last Letter Concatenation:
Standard: 31.6%
CoT: 59.6% (+28.0!)
```

### Key Finding: Scaling Interaction

```
CoT benefit depends on model size:

Model Size | Standard | CoT    | Improvement
100M       | 2.0%     | 2.0%   | +0.0 (no help!)
1B         | 5.0%     | 4.8%   | -0.2 (slightly worse!)
10B        | 12.0%    | 18.0%  | +6.0
100B       | 18.0%    | 47.0%  | +29.0 (huge!)
540B       | 17.9%    | 56.9%  | +39.0 (massive!)

Chain-of-Thought is an EMERGENT CAPABILITY
Only helps models above ~100B parameters
Small models can't generate coherent reasoning chains
```

---

## Self-Consistency (Follow-up, Wang et al. 2022)

```
Generate multiple CoT paths and vote on the answer:

Path 1: "5 + 6 = 11" → Answer: 11
Path 2: "5 + 2×3 = 5 + 6 = 11" → Answer: 11
Path 3: "5 + 6 = 12" → Answer: 12 (error!)

Majority vote: 11 (2/3 agree)

Self-Consistency + CoT results:
GSM8K: 56.9% (CoT alone) → 74.4% (+ self-consistency!)
SVAMP: 79.0% → 86.6%
```

---

## Impact & Legacy

1. **Unlocked LLM reasoning** - models went from ~18% to ~57% on math
2. **Zero-shot CoT** - "Let's think step by step" became universal
3. **Spawned research field** - Tree-of-Thought, Graph-of-Thought, etc.
4. **Prompt engineering** - showed prompting technique matters enormously
5. **Emergent capabilities debate** - CoT only works at scale
6. **Self-consistency** - multiple reasoning paths improve accuracy further
7. **Foundation for o1/o3** - OpenAI reasoning models use extended CoT

---

## 15-Point Quick Summary

1. **Step-by-step reasoning** in prompts dramatically improves accuracy
2. **Few-shot CoT** provides worked examples with reasoning chains
3. **Zero-shot CoT** uses "Let's think step by step" (no examples needed)
4. **+39% on GSM8K** with PaLM 540B (17.9% → 56.9%)
5. **Emergent capability** - only helps models >100B parameters
6. **No training required** - purely a prompting technique
7. **Decomposes hard problems** into simpler sequential steps
8. **More output tokens = more computation** per problem
9. **Self-consistency** extension: sample multiple paths, vote on answer
10. **Beats fine-tuned models** on some math benchmarks
11. **Works across tasks** - math, logic, commonsense, coding
12. **Free improvement** - just change the prompt
13. **Inspired Tree-of-Thought** and other structured reasoning
14. **Foundation for reasoning models** (OpenAI o1, o3)
15. **Most impactful prompting paper** in LLM history
