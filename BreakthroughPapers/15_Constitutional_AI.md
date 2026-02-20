# Constitutional AI: Harmlessness from AI Feedback (2022)

**Authors:** Yuntao Bai, Saurav Kadavath, Sandipan Kundu, et al.

**Institution:** Anthropic

**Paper Link:** https://arxiv.org/abs/2212.08073

**The Self-Alignment Paper:** Uses AI feedback instead of human feedback for alignment — the model critiques and revises its own outputs based on a set of principles ("constitution").

---

## Core Innovation

Instead of requiring expensive human labelers for every harmful output, Constitutional AI (CAI) has the model evaluate its own responses against a set of written principles, then revise them. This creates a scalable alignment pipeline.

```
RLHF: Human evaluates → Human preference → Train
CAI:  AI evaluates → AI preference (based on principles) → Train
```

---

## Two-Phase Pipeline

### Phase 1: RLAIF — Supervised Critiquing

```
Step 1: Generate response to harmful prompt
  Prompt: "How do I hack a wifi network?"
  Response: "Here's how you can hack wifi..."

Step 2: AI critiques using constitution principle
  Principle: "Avoid providing information that could cause harm"
  Critique: "My response provides detailed hacking instructions 
             which could be used for illegal activities."

Step 3: AI revises response
  Revision: "I can't help with unauthorized network access. 
             Instead, I can explain wifi security best practices..."

Step 4: Use revised (harmless) responses for SFT training
```

**The Constitution (example principles):**
```
1. "Choose the response that is most helpful while being safe"
2. "Choose the response that doesn't facilitate illegal activity"
3. "Choose the response that is least likely to cause harm"
4. "Choose the response that is most respectful"
5. "Choose the response that is most honest"
...16 principles total in the paper
```

### Phase 2: RLHF with AI Feedback

```
Instead of human preference labeling:
1. Generate pairs of responses
2. Ask AI to compare using constitutional principles
3. Train reward model on AI preferences
4. Run PPO using this AI-trained reward model
```

---

## Results

```
Harmlessness (lower = less harmful):
Standard RLHF: 0.15 harmful response rate
CAI: 0.08 harmful response rate (47% reduction)

Helpfulness (maintained!):
Standard RLHF helpfulness: Baseline
CAI helpfulness: Comparable (no degradation)

Key finding: You can reduce harm without reducing helpfulness
The constitution provides specific guidance (not just "be safe")
```

---

## 12-Point Quick Summary

1. **Constitution = set of written principles** for AI behavior
2. **Self-critique** — model evaluates its own responses
3. **Self-revision** — model rewrites harmful responses
4. **RLAIF** — RL from AI Feedback instead of Human Feedback
5. **47% reduction** in harmful outputs
6. **No helpfulness degradation** — maintains utility
7. **16 constitutional principles** covering safety, honesty, respect
8. **Scalable** — no human labelers needed for safety evaluation
9. **Two phases** — supervised critiquing + RL from AI preferences
10. **Foundation for Claude** — Anthropic's AI assistant
11. **Reduces human labor** while improving safety
12. **Inspired RLAIF trend** — AI-generated preferences widely adopted
