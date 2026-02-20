# Toolformer: Language Models Can Teach Themselves to Use Tools (2023)

**Authors:** Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, et al.

**Institution:** Meta AI Research

**Paper Link:** https://arxiv.org/abs/2302.04761

**The Tool-Use Paper:** Showed that LLMs can learn to use external tools (calculators, search, translation, calendars) by self-generating training examples — no human annotation required.

---

## Core Innovation

Toolformer teaches a language model to decide WHEN and HOW to call external APIs by generating its own supervised training data, then fine-tuning on it.

```
Standard LM: "The population of France is [generates from memory]"
Toolformer:  "The population of France is [QA("population France")] → 67 million"

The model learns to insert API calls where they help predict the next token
```

---

## Training Pipeline

### Step 1: Sample API Calls

```
For each text document, use few-shot prompting to have the model
suggest where API calls would be helpful:

Input: "The President of the US is Joe Biden"
Model suggests: "The President of the US is [QA("President US")] Joe Biden"

APIs available:
- Calculator: [Calculator("354 × 7")]
- Q&A: [QA("capital of France")]
- Wikipedia: [WikiSearch("photosynthesis")]
- Calendar: [Calendar()]
- Machine Translation: [MT("Bonjour", "en")]
```

### Step 2: Execute API Calls

```
Run each suggested API call and get results:
[QA("President US")] → "Joe Biden"
[Calculator("354 × 7")] → "2478"
```

### Step 3: Filter Useful Calls

```
Keep API call if it HELPS predict the next token:

L_without = CrossEntropy(text without API call)
L_with = CrossEntropy(text with API call + result)

Keep if: L_without - L_with > threshold

"Population of France is [QA(...)] → 67M" → KEEP (helps predict "67")
"The cat sat [QA("cat sitting")] on the mat" → DISCARD (doesn't help)
```

### Step 4: Fine-tune

```
Add kept examples to training data
Fine-tune LM to generate API calls in text
Model learns exactly WHEN tools are useful
```

---

## Results

```
Math (GSM8K-style):
LM alone: 8.3%
+ Calculator tool: 43.2% (+34.9%!)

Question Answering:
LM alone: 35.7%
+ QA tool: 48.0% (+12.3%)

Temporal Reasoning:
LM alone: 47.2%
+ Calendar: 56.8% (+9.6%)

Multilingual QA:
+ Translation tool: Significant improvement on non-English
```

---

## 10-Point Quick Summary

1. **Self-supervised tool learning** — no human annotation for tool use
2. **Model generates its own training data** for when to use tools
3. **Filter by usefulness** — only keep API calls that improve prediction
4. **Calculator, QA, Search, Calendar, Translation** tools integrated
5. **+34.9% on math** with calculator tool (+8.3% → 43.2%)
6. **Learns WHEN to use tools** — not every input needs a tool
7. **API calls embedded in text** — special token format
8. **Fine-tuned on ~25K tool-use examples** (self-generated)
9. **Foundation for function calling** in GPT-4, Claude, Gemini
10. **Proved LLMs can learn tool use** without explicit human teaching
