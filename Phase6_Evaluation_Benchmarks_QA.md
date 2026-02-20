# Phase 6: Evaluation & Benchmarks - Q&A

## Evaluation Fundamentals

### Q1: Why is LLM evaluation so difficult, and what are the main approaches?

**A:** LLM evaluation is hard because language models perform open-ended tasks with subjective quality — unlike classification where accuracy is clear, "good text generation" is ambiguous.

**Three main evaluation approaches:**

```
1. Automated benchmarks:
   - Standardized test sets with known answers
   - MMLU, GSM8K, HumanEval, HellaSwag, etc.
   - Pro: Reproducible, fast, cheap
   - Con: Can be gamed, may not reflect real-world use

2. Human evaluation:
   - Human judges rate model outputs
   - Chatbot Arena, side-by-side comparisons
   - Pro: Best proxy for actual user satisfaction
   - Con: Expensive, slow, subjective

3. Model-based evaluation (LLM-as-judge):
   - GPT-4 / Claude evaluates other models
   - MT-Bench, AlpacaEval
   - Pro: Scalable, consistent
   - Con: Biases (prefers verbose, similar style)
```

---

### Q2: What are the most important LLM benchmarks and what do they measure?

**A:** Each benchmark tests specific capabilities:

**Knowledge & Reasoning:**

| Benchmark | What it Tests | Format | Examples |
|-----------|--------------|--------|----------|
| **MMLU** | 57 subjects from STEM to humanities | Multiple choice (4 options) | 14,042 questions |
| **ARC** | Grade-school science | Multiple choice | Easy + Challenge sets |
| **HellaSwag** | Commonsense sentence completion | 4-way choice | 10K questions |
| **WinoGrande** | Pronoun resolution / commonsense | Binary choice | 44K questions |
| **TruthfulQA** | Factual accuracy, resist misconceptions | Generation/MC | 817 questions |
| **BoolQ** | Yes/no reading comprehension | Binary | 16K questions |

**Math & Reasoning:**

| Benchmark | What it Tests | Format |
|-----------|--------------|--------|
| **GSM8K** | Grade school math word problems | Free-form generation |
| **MATH** | Competition math (AMC, AIME) | Free-form with LaTeX |
| **AIME** | American Math Invitational | 15 problems, answer 0-999 |

**Code Generation:**

| Benchmark | What it Tests | Format |
|-----------|--------------|--------|
| **HumanEval** | Python function completion | 164 problems, pass@k |
| **MBPP** | Basic Python programming | 974 problems |
| **SWE-bench** | Real GitHub issue resolution | Full repo context |
| **Codeforces** | Competitive programming | ELO rating |

**Conversation & Instruction Following:**

| Benchmark | What it Tests | Format |
|-----------|--------------|--------|
| **MT-Bench** | Multi-turn conversation quality | LLM-as-judge, 1-10 score |
| **AlpacaEval** | Instruction following | Win rate vs GPT-4 |
| **Chatbot Arena** | Overall chat quality | Human ELO rating |
| **IFEval** | Precise instruction following | Verifiable constraints |

---

### Q3: How does the MMLU benchmark work and why is it the most cited metric?

**A:** MMLU (Massive Multitask Language Understanding) tests knowledge across 57 academic subjects.

**Structure:**
```
57 subjects organized into 4 categories:
- STEM: Physics, Chemistry, CS, Math, Engineering (17 subjects)
- Humanities: History, Philosophy, Law (13 subjects)
- Social Sciences: Psychology, Economics, Politics (12 subjects)
- Other: Professional medicine, accounting, etc. (15 subjects)

Format: 4-way multiple choice
Example:
Q: "In the OSI model, which layer is responsible for routing?"
(A) Application  (B) Transport  (C) Network  (D) Data Link
Answer: C

Evaluation:
- 5-shot: Model sees 5 examples before answering
- Report: Overall accuracy + per-category accuracy
```

**Scoring across models (5-shot):**
```
GPT-3 175B:     43.9%
LLaMA-65B:      63.4%
GPT-3.5:        70.0%
LLaMA-3 70B:    79.5%
GPT-4:          86.4%
Claude 3 Opus:  86.8%
GPT-4o:         88.7%
Random guess:   25.0%
Human expert:   ~89.8%
```

**Why MMLU dominates:**
- Broad coverage (57 subjects = general intelligence proxy)
- Simple format (multiple choice = easy to evaluate)
- Consistent methodology (5-shot, accuracy metric)
- Large enough to be statistically meaningful (14K questions)

---

### Q4: What is perplexity and why is it the fundamental language model metric?

**A:** Perplexity measures how "surprised" a model is by text — lower perplexity means better language modeling.

```
Perplexity = exp(-1/N × Σ log P(token_i | context))

= exp(cross-entropy loss)

= 2^(bits per token)  [if using log base 2]

Interpretation:
- PPL = 1: Perfect prediction (impossible for real text)
- PPL = 10: Model is as uncertain as choosing between 10 equally likely tokens
- PPL = 100: As uncertain as choosing from 100 tokens
- PPL = 50000: Random guess over 50K vocab (worst)
```

**Typical values:**
```
Model                  Perplexity (WikiText-103)
LSTM (2018)            ~65
GPT-2 (1.5B)          ~18
GPT-3 (175B)          ~10
LLaMA-65B             ~3.5
State-of-the-art      ~3.0
```

**Limitations:**
```
1. Lower PPL ≠ better assistant
   A model memorizing Wikipedia has low PPL but can't chat

2. Dataset-dependent
   PPL on Wikipedia ≠ PPL on code ≠ PPL on chat

3. Tokenizer-dependent
   Different tokenizers give different PPL (not comparable!)

4. Doesn't measure reasoning
   "2+2=5" might have low PPL if the model learned wrong patterns
```

---

### Q5: What is pass@k and how does it evaluate code generation?

**A:** pass@k measures the probability that at least one of k generated code samples passes all test cases.

```
pass@k = 1 - C(n-c, k) / C(n, k)

Where:
- n: total samples generated (typically n=200)
- c: number that pass all tests
- k: number of samples we select
- C(a,b): combinations "a choose b"

Simpler approximation:
pass@1 ≈ c/n (fraction that pass)
pass@10 ≈ probability at least 1 of 10 passes
pass@100 ≈ probability at least 1 of 100 passes
```

**HumanEval results (pass@1):**
```
Codex (12B):         28.8%
GPT-3.5:             48.1%
GPT-4:               67.0%
Claude 3.5 Sonnet:   92.0%
DeepSeek-Coder-V2:   90.2%
```

---

### Q6: What is Chatbot Arena and why is ELO rating important?

**A:** Chatbot Arena (LMSYS) is a crowdsourced platform where users blind-test two LLMs side-by-side and vote for the better response. It produces an ELO rating similar to chess.

```
How it works:
1. User submits a prompt
2. Two anonymous models respond
3. User votes: Model A wins, Model B wins, or Tie
4. ELO ratings updated based on result

ELO formula:
E_A = 1 / (1 + 10^((R_B - R_A)/400))
R_A_new = R_A + K × (S_A - E_A)

Where:
- R_A, R_B: current ratings
- E_A: expected win probability
- S_A: actual result (1=win, 0.5=tie, 0=loss)
- K: update magnitude
```

**Chatbot Arena rankings (approximate, Feb 2025):**
```
Model                    ELO
GPT-4o                   ~1280
Claude 3.5 Sonnet        ~1275
Gemini 1.5 Pro          ~1260
LLaMA-3.1 405B          ~1240
Mistral Large            ~1220
Mixtral-8x7B             ~1180
LLaMA-3 70B              ~1190
GPT-3.5                  ~1110
```

**Why ELO matters:**
- Based on real user preferences (not artificial benchmarks)
- Captures overall "vibe" — helpfulness, style, correctness
- Hard to game (blind, diverse prompts)
- Community-driven and transparent

---

### Q7: What is the difference between few-shot, zero-shot, and fine-tuned evaluation?

**A:** These represent different ways to evaluate model capabilities:

```
Zero-shot (hardest):
Prompt: "Is this review positive or negative? 'Great movie!'"
No examples given, model must understand task from instruction alone

Few-shot (k-shot):
Prompt: 
"Example 1: 'Terrible film' → Negative
 Example 2: 'Loved it!' → Positive
 Classify: 'Great movie!' →"
Model gets k examples in the prompt

Fine-tuned:
Train the model on labeled sentiment data
Then evaluate on held-out test set
Best quality but requires labeled data and training
```

**Performance comparison (MMLU as example):**
```
GPT-3 175B:
  0-shot: 41.4%
  5-shot: 43.9%
  Fine-tuned: 53.0%

GPT-4:
  0-shot: 83.6%
  5-shot: 86.4%
  Fine-tuned: N/A (already strong)
```

---

### Q8: What are contamination and benchmark saturation problems?

**A:** Two critical threats to meaningful evaluation:

**Data contamination:**
```
Problem: Model's training data contains benchmark test questions!

Example:
If GSM8K problems appear in the training corpus:
- Model "memorizes" answers instead of learning to reason
- High scores don't reflect genuine capability
- Model appears better than it actually is

Detection methods:
1. N-gram overlap analysis
2. Canary strings (insert unique identifiers)
3. Held-out test sets created after training cutoff
4. Dynamic benchmarks (newly generated problems)
```

**Benchmark saturation:**
```
Problem: Top models all score 90%+ on older benchmarks

MMLU:     GPT-4 86.4%, Claude 86.8% — near ceiling
HellaSwag: GPT-4 95.3% — effectively solved
BoolQ:    Most models >90% — no longer discriminative

Response: Create harder benchmarks
- MMLU-Pro: Harder, 10 options instead of 4
- GPQA: PhD-level science questions
- Humanity's Last Exam: Expert-curated hard problems
- SWE-bench Verified: Real software engineering challenges
```

---

### Q9: How do you evaluate hallucination and factual accuracy?

**A:** Hallucination evaluation checks whether model outputs are factually grounded.

**Types of hallucination:**
```
1. Factual hallucination:
   "Einstein won the Nobel Prize in 1923" 
   → Wrong year (actually 1921)

2. Fabrication:
   "The Smith et al. (2021) study showed..." 
   → Paper doesn't exist at all

3. Inconsistency:
   "The population is 5 million... later: The 3 million residents..."
   → Self-contradictory within response
```

**Evaluation benchmarks:**

| Benchmark | What it Measures | Method |
|-----------|-----------------|--------|
| TruthfulQA | Resists common misconceptions | 817 adversarial questions |
| FActScore | Factual precision of biographies | Decompose into atomic facts, verify each |
| HaluEval | Hallucination detection | Binary classification of hallucinated text |

**FActScore methodology:**
```
1. Generate biography of a person
2. Decompose into atomic facts:
   - "Barack Obama was born in Honolulu" → Fact 1
   - "He attended Columbia University" → Fact 2
   - "He studied chemistry" → Fact 3 (WRONG!)
3. Verify each fact against Wikipedia
4. Score = fraction of correct facts

GPT-4: ~75% FActScore
ChatGPT: ~58% FActScore
```

---

### Q10: What metrics are used for evaluating text generation quality?

**A:** Different metrics capture different aspects of generated text:

**Automatic metrics:**

```
ROUGE (Recall-Oriented Understudy for Gisting Evaluation):
  ROUGE-1: Unigram overlap with reference
  ROUGE-2: Bigram overlap
  ROUGE-L: Longest common subsequence
  Used for: Summarization
  Limitation: Surface-level, doesn't capture meaning

BLEU (Bilingual Evaluation Understudy):
  Precision of n-gram matches with reference
  BLEU = BP × exp(Σ wₙ log pₙ)
  Used for: Translation
  Limitation: Penalizes valid paraphrases

BERTScore:
  Semantic similarity using BERT embeddings
  Computes cosine similarity of token embeddings
  Used for: Any text generation
  Better than ROUGE/BLEU at capturing meaning

METEOR:
  Harmonic mean of precision and recall
  Includes synonym matching and stemming
  Better correlation with human judgment than BLEU
```

**Human evaluation dimensions:**
```
1. Fluency: Is the text grammatically correct and natural?
2. Coherence: Does the text flow logically?
3. Relevance: Does it address the prompt?
4. Factuality: Is the information accurate?
5. Helpfulness: Does it actually help the user?
6. Safety: Is the content harmful?
```

---

**End of Phase 6 Q&A**

*This covers evaluation fundamentals, benchmarks (MMLU, GSM8K, HumanEval, Chatbot Arena), perplexity, pass@k, few/zero-shot evaluation, contamination, hallucination metrics, and text generation quality metrics.*
