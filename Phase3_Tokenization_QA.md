# Phase 3: Tokenization Deep-Dive - Q&A

## Tokenization Fundamentals

### Q1: What is tokenization and why is it the first critical step in LLM processing?

**A:** Tokenization converts raw text into discrete numerical units (tokens) that neural networks can process.

**Why it's critical:**
```
Text: "Hello world"
↓ Tokenization
Tokens: ["Hello", "world"]
↓ Token IDs
Numbers: [15496, 995]
↓ Embedding lookup
Vectors: [[0.2, -0.5, ...], [0.8, 0.1, ...]]
```

**The granularity trade-off:**

| Level | Example | Vocab Size | Seq Length | OOV Problem |
|-------|---------|-----------|------------|-------------|
| **Character** | ['H','e','l','l','o'] | ~256 | Very long | None |
| **Word** | ["Hello"] | 500K+ | Short | Severe |
| **Subword** | ["He","llo"] | 30-50K | Moderate | None |

**Modern LLMs all use subword tokenization** because it balances:
- Small vocabulary (30-50K tokens)
- Reasonable sequence lengths
- No out-of-vocabulary problem (can decompose rare words into known subwords)

---

### Q2: What is Byte Pair Encoding (BPE) and how does it work step-by-step?

**A:** BPE is a data-driven algorithm that iteratively merges the most frequent adjacent pairs of symbols.

**Training algorithm:**

**Step 1 - Initialize with characters:**
```
Corpus: "low low low lower lowest"

Tokenized by character (with end-of-word marker '_'):
l o w _ | l o w _ | l o w _ | l o w e r _ | l o w e s t _

Vocabulary: {l, o, w, _, e, r, s, t}
```

**Step 2 - Count adjacent pairs:**
```
(l, o): 5    ← Most frequent
(o, w): 5
(w, _): 3
(w, e): 2
(e, r): 1
(e, s): 1
(s, t): 1
(t, _): 1
(r, _): 1
```

**Step 3 - Merge most frequent pair:**
```
Merge (l, o) → lo
New corpus: lo w _ | lo w _ | lo w _ | lo w e r _ | lo w e s t _
New vocabulary: {lo, w, _, e, r, s, t}
```

**Step 4 - Repeat until desired vocab size:**
```
Iteration 2: Merge (lo, w) → low     → "low _ | low _ | low _ | low e r _ | low e s t _"
Iteration 3: Merge (low, _) → low_   → "low_ | low_ | low_ | low e r _ | low e s t _"
Iteration 4: Merge (e, r) → er       → "low_ | low_ | low_ | low er _ | low e s t _"
...continue until vocab = 50,000
```

**Encoding new text (inference):**
```python
# Apply learned merges in order
text = "lowest"
tokens = list(text)  # ['l','o','w','e','s','t']

# Apply merge 1: l+o → lo
tokens = ['lo','w','e','s','t']
# Apply merge 2: lo+w → low
tokens = ['low','e','s','t']
# Apply merge 5: s+t → st (if learned)
tokens = ['low','e','st']
# Apply merge 8: e+st → est (if learned)
tokens = ['low','est']
```

**Key properties:**
- **No OOV words:** Falls back to individual characters for unknown words
- **Deterministic:** Same text → same tokens
- **Data-driven:** Common words become single tokens; rare words split into subwords
- **Compression:** Frequent patterns get shorter representations

**Used by:** GPT-2, GPT-3, GPT-4, RoBERTa, BART, Codex

---

### Q3: How does WordPiece differ from BPE?

**A:** WordPiece uses a **likelihood-based** criterion instead of BPE's **frequency-based** criterion for choosing merges.

**BPE criterion:**
```
Score(a, b) = count(a, b)
→ Merge the most FREQUENT pair
```

**WordPiece criterion:**
```
Score(a, b) = P(ab) / [P(a) × P(b)]

Or equivalently in log space:
Score(a, b) = log P(ab) - log P(a) - log P(b)

→ Merge the pair that maximizes LIKELIHOOD improvement
```

**Intuitive difference:**
```
BPE: "What pair appears most often?"
WordPiece: "What pair, when merged, best predicts the training data?"

Example:
('t','h') appears 1000 times → BPE might merge
('q','z') appears 1000 times → BPE might merge equally

WordPiece prefers ('t','h') because "th" is a meaningful English unit,
while "qz" co-occurring 1000 times is likely coincidental noise
```

**BERT's WordPiece details:**
```
Vocabulary: 30,522 tokens
Uses '##' prefix for continuation tokens:
  "playing" → ["play", "##ing"]
  "unhappiness" → ["un", "##hap", "##pi", "##ness"]

'##' tells the model: "this token continues the previous word"
```

**Practical difference:** Both BPE and WordPiece produce very similar vocabularies and results (~1-2% difference). The choice is often organizational.

| Feature | BPE | WordPiece |
|---------|-----|-----------|
| **Merge criterion** | Frequency | Likelihood |
| **Continuation marker** | None or 'Ġ' | '##' |
| **Used by** | GPT-2/3/4, RoBERTa | BERT, DistilBERT |
| **Developed by** | Sennrich et al. | Google |

---

### Q4: What is SentencePiece and why is it the modern standard for LLMs?

**A:** SentencePiece is a **language-agnostic** tokenization library that treats text as a raw Unicode stream without pre-tokenization.

**The revolution:**

**Traditional approach (language-specific):**
```python
# Step 1: Pre-tokenize using rules
text = "Hello, world! How are you?"
words = text.split()  # ['Hello,', 'world!', 'How', 'are', 'you?']

# FAILS for Chinese: "你好世界" → ["你好世界"] (no spaces!)
# FAILS for Japanese: "こんにちは世界" → ["こんにちは世界"]

# Step 2: Apply BPE per word
tokens = [bpe(w) for w in words]
```

**SentencePiece approach (language-agnostic):**
```python
# No pre-tokenization! Treat as raw Unicode
text = "Hello, world!"   # Works
text = "你好世界"          # Works
text = "مرحبا بالعالم"    # Works
text = "mixed日本語text"  # Works

tokens = sentencepiece.encode(text)
```

**Space handling with '▁' (U+2581):**
```
Traditional: "Hello world" → ["Hello", "world"] → "Helloworld" (lost space!)

SentencePiece: "Hello world" → ["▁Hello", "▁world"]
Detokenize:    ["▁Hello", "▁world"] → "Hello world" ← Perfect recovery!
```

**Two algorithm modes:**

**1. BPE mode:** Same as standard BPE but applied to raw Unicode
```python
spm.SentencePieceTrainer.train(model_type='bpe', vocab_size=32000, ...)
```

**2. Unigram mode (unique to SentencePiece):**
```
Top-down approach (opposite of BPE):
1. Start with LARGE vocabulary (all substrings up to length L)
2. Compute loss = -∑ log P(token_i) for corpus
3. For each token, compute: "How much does loss increase if I remove this?"
4. Remove tokens with smallest loss increase
5. Repeat until desired vocab size

P(sentence) = ∏ᵢ P(token_i)
Find optimal tokenization via Viterbi algorithm
```

**Why modern LLMs prefer it:**

| Model | Tokenizer | Why |
|-------|-----------|-----|
| LLaMA 1/2/3 | SentencePiece BPE | Multilingual, 32K vocab |
| Mistral/Mixtral | SentencePiece BPE | Same as LLaMA |
| T5 | SentencePiece Unigram | Perfect reconstruction for seq2seq |
| Gemini | SentencePiece | Multimodal, multilingual |

**Practical usage:**
```python
import sentencepiece as spm

# Train
spm.SentencePieceTrainer.train(
    input='corpus.txt',
    model_prefix='tokenizer',
    vocab_size=32000,
    model_type='bpe',
    character_coverage=0.9995,
    pad_id=0, unk_id=1, bos_id=2, eos_id=3
)

# Use
sp = spm.SentencePieceProcessor(model_file='tokenizer.model')
ids = sp.encode("Hello world!", out_type=int)    # [15043, 1762, 508]
text = sp.decode(ids)                             # "Hello world!"
assert text == "Hello world!"                     # Always true!
```

---

### Q5: What are special tokens and why do LLMs need them?

**A:** Special tokens are reserved vocabulary entries with specific control functions.

**Essential special tokens:**

| Token | Purpose | Example |
|-------|---------|---------|
| `[PAD]` / `<pad>` | Equalize batch lengths | `["Hello", "<pad>", "<pad>"]` |
| `[UNK]` / `<unk>` | Unknown words | Rarely needed with subword tokenizers |
| `<BOS>` / `<s>` | Start of sequence | Generation begins here |
| `<EOS>` / `</s>` | End of sequence | Generation stops here |
| `[CLS]` | Sequence classification (BERT) | Hidden state used for predictions |
| `[SEP]` | Segment separator (BERT) | Separates sentence pairs |
| `[MASK]` | Masked prediction (BERT) | Training objective marker |

**1. Padding and attention masks:**
```python
# Batch of variable-length sequences:
seq1 = [101, 2023, 102]      # 3 tokens
seq2 = [101, 2023, 2003, 102] # 4 tokens

# Pad seq1:
seq1_padded = [101, 2023, 102, 0]  # 0 = [PAD]

# CRITICAL: Create attention mask
mask1 = [1, 1, 1, 0]  # Don't attend to PAD
mask2 = [1, 1, 1, 1]

# In attention computation:
scores = scores.masked_fill(mask == 0, float('-inf'))
# PAD positions get -∞ → zero after softmax
```

**2. Chat/instruction tokens (modern LLMs):**
```
# ChatML format (GPT-4, Mistral):
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is 2+2?<|im_end|>
<|im_start|>assistant
2+2 equals 4.<|im_end|>

# LLaMA Chat format:
[INST] <<SYS>>
You are a helpful assistant.
<</SYS>>
What is 2+2? [/INST]
2+2 equals 4.</s>
```

**3. Why special tokens matter for fine-tuning:**
```python
# Must resize embeddings when adding special tokens!
tokenizer.add_special_tokens({'additional_special_tokens': ['<|tool_call|>']})
model.resize_token_embeddings(len(tokenizer))
# New token gets randomly initialized embedding
# Must fine-tune to learn its meaning
```

---

### Q6: How does vocabulary size affect model performance?

**A:** Vocabulary size is a critical hyperparameter that trades off between sequence length, embedding size, and coverage.

**The trade-off:**

```
Small vocabulary (1000 tokens):
"artificial intelligence" → ["art", "if", "ici", "al", "in", "tell", "ig", "ence"]
- Sequences are VERY long (more tokens per word)
- Model sees less context per window
- But: smaller embedding matrix, fewer parameters

Large vocabulary (200,000 tokens):
"artificial intelligence" → ["artificial", "intelligence"]
- Sequences are short
- But: enormous embedding matrix
- Many tokens rarely seen → poorly trained embeddings
```

**Optimal range for different models:**

| Model | Vocab Size | Rationale |
|-------|-----------|-----------|
| GPT-2 | 50,257 | English-focused, byte-level BPE |
| BERT | 30,522 | English + basic multilingual |
| LLaMA | 32,000 | Multilingual but compact |
| LLaMA 3 | 128,256 | Heavily multilingual, code-heavy |
| GPT-4 (est.) | 100,000+ | Multilingual + code |

**Impact on cost:**
```
Bigger vocab → fewer tokens per text → cheaper inference!

Example (same 1000-word document):
Vocab 32K: ~1,200 tokens → $0.0012 at $1/1M tokens
Vocab 128K: ~800 tokens → $0.0008 at $1/1M tokens

33% cheaper! This is why LLaMA 3 expanded vocabulary
```

**Embedding matrix size:**
```
vocab_size × d_model = parameters

LLaMA (32K × 4096): 131M parameters in embeddings (5% of 7B)
LLaMA 3 (128K × 4096): 524M parameters in embeddings (7.5% of 7B)
```

**Impact on training:**
```
Rare tokens: If a token appears <100 times in training,
its embedding is poorly trained → bad predictions

Larger vocab → more rare tokens → more poorly trained embeddings
Smaller vocab → fewer rare tokens → better average quality
```

**The modern trend:**
- Earlier models: 30-50K tokens
- Modern models: 100-128K tokens
- Why? Better multilingual support + code + efficiency at inference
- Training data now large enough to support bigger vocabularies

---

### Q7: What is Byte-level BPE and how does it handle ANY text?

**A:** Byte-level BPE operates on raw bytes (0-255) instead of Unicode characters, guaranteeing it can represent any input.

**Standard BPE problem:**
```
Base vocabulary = Unicode characters (~150,000 possible)
Some characters never seen in training
Result: Some inputs produce [UNK] tokens
```

**Byte-level BPE solution:**
```
Base vocabulary = 256 bytes (0x00 to 0xFF)
ANY text = sequence of bytes
EVERY possible input can be tokenized!

Example:
"Hello" in UTF-8: [72, 101, 108, 108, 111]
"你好" in UTF-8:   [228, 189, 160, 229, 165, 189]
"🚀" in UTF-8:    [240, 159, 154, 128]

All just sequences of bytes → always tokenizable
```

**GPT-2's approach:**
```python
# GPT-2 byte-level BPE
# Maps 256 bytes to printable Unicode characters for readability:
byte 0x20 (space) → 'Ġ'
byte 0x0A (newline) → 'Ċ'

"Hello world" → "HelloĠworld"  # Ġ represents the space byte

Then apply standard BPE to these printable representations
```

**Advantages:**
- **Complete coverage**: Can tokenize any byte sequence
- **No [UNK]**: Never produces unknown tokens
- **Unicode-free**: No need to understand Unicode encoding
- **Simple**: Just 256 base tokens

**Disadvantages:**
- **Multi-byte characters**: Non-ASCII chars become multiple base tokens
- **Longer sequences**: CJK/emoji/special chars use more tokens
- **Slightly worse for non-English**: "你好" = 6 bytes = potentially 6 tokens (vs 2 with SentencePiece)

**Used by:** GPT-2, GPT-3, GPT-4, Codex, BART

---

### Q8: What is the fertility score and how do you evaluate tokenizer quality?

**A:** Fertility is the average number of tokens produced per word. Lower fertility = better tokenizer (for that language).

**Fertility formula:**
```
Fertility = Number of tokens / Number of words

Example:
Text: "The cat sat on the mat" (6 words)
Tokens: ["The", "cat", "sat", "on", "the", "mat"] (6 tokens)
Fertility = 6/6 = 1.0 ← Perfect (each word = one token)

Text: "Uncharacteristically" (1 word)
Tokens: ["Un", "character", "istically"] (3 tokens)
Fertility = 3/1 = 3.0 ← Higher fertility (word split into 3)
```

**Why it matters:**
```
Higher fertility:
→ More tokens per text
→ More compute needed
→ Shorter effective context
→ Higher API cost
→ Slower inference

Model with 4096 context window:
Fertility 1.3 → fits ~3,150 words
Fertility 2.5 → fits ~1,640 words (almost half!)
```

**Fertility across languages (GPT-2 tokenizer):**

| Language | Fertility | Notes |
|----------|-----------|-------|
| English | ~1.3 | Optimized for English |
| French | ~1.5 | Similar to English |
| German | ~1.8 | Compound words split more |
| Chinese | ~3.5 | Each character often 2+ tokens |
| Hindi | ~4.0 | Different script, high byte count |
| Japanese | ~3.8 | Mixed scripts (hiragana, kanji, katakana) |

**This is why LLaMA 3 expanded to 128K vocab** - dramatically improved non-English fertility.

**Other evaluation metrics:**

**1. Unknown token rate:**
```
UNK_rate = count(UNK tokens) / total tokens

Ideal: 0% (modern subword tokenizers achieve this)
```

**2. Compression ratio:**
```
Compression = Original text bytes / Number of tokens

Higher = better compression
Typical: 3-4 bytes per token for English
```

**3. Tokenization consistency:**
```
Same word should tokenize the same way regardless of context:
"run" in "I run" → ["run"]
"run" in "running" → ["run", "ning"]
  ↑ Different! But acceptable for subword tokenization
```

**4. Downstream task performance:**
```
Ultimately, the best tokenizer is the one that leads to
best performance on downstream tasks (perplexity, accuracy, etc.)
```

---

### Q9: How does tokenization affect multilingual models?

**A:** Tokenization creates a fundamental inequality between languages unless carefully designed.

**The problem:**

```
English-trained BPE on different languages:

English: "Hello, how are you?" → 5 tokens (fertility ~1.0)
Chinese: "你好，你怎么样？" → 15 tokens! (fertility ~3.0)
Hindi: "नमस्ते, आप कैसे हैं?" → 20 tokens! (fertility ~4.0)

Same meaning costs 3-4x more tokens in non-English languages!
```

**Consequences:**
```
1. Non-English text uses 3-4x more tokens
2. Context window effectively 3-4x smaller for non-English
3. API costs 3-4x higher for non-English
4. Training sees fewer "semantic units" for non-English
5. Performance worse for non-English
```

**Solutions:**

**1. Balanced training corpus:**
```python
# Instead of 90% English:
training_data = {
    'English': '30%',
    'Chinese': '10%',
    'Spanish': '8%',
    'Hindi': '5%',
    # ... other languages
    # More balanced → more multilingual tokens learned
}
```

**2. Larger vocabulary:**
```
LLaMA (32K vocab): Chinese fertility ~3.0
LLaMA 3 (128K vocab): Chinese fertility ~1.8 ← Much better!

Bigger vocab can include more language-specific tokens
```

**3. SentencePiece with character_coverage:**
```python
spm.SentencePieceTrainer.train(
    character_coverage=0.9999,  # Cover 99.99% of chars
    # Ensures non-Latin scripts get adequate coverage
)
```

**4. Language-weighted BPE:**
```
During merge selection, weight pair frequencies by language:
- If a merge helps Chinese tokenization, give it bonus weight
- Ensures non-English patterns get merged too
```

**Modern models' approaches:**

| Model | Vocab | Multilingual Strategy |
|-------|-------|-----------------------|
| mBERT | 110K | WordPiece on 104 languages |
| XLM-R | 250K | SentencePiece on 100 languages |
| LLaMA 2 | 32K | Mostly English, poor multilingual |
| LLaMA 3 | 128K | Better balanced, improved non-English |
| Gemini | ~256K | Heavily multilingual from start |

---

### Q10: What is the tiktoken library and how does GPT-4's tokenizer work?

**A:** tiktoken is OpenAI's fast BPE tokenizer library, used by GPT-3.5 and GPT-4.

**Key features:**
```python
import tiktoken

# GPT-4 encoding
enc = tiktoken.encoding_for_model("gpt-4")

# Encode
tokens = enc.encode("Hello, world!")
# [9906, 11, 1917, 0]

# Decode
text = enc.decode(tokens)
# "Hello, world!"

# Count tokens (important for API cost)
num_tokens = len(enc.encode("Your long text here..."))
```

**GPT-4 tokenizer details:**
```
Name: cl100k_base
Vocabulary: ~100,000 tokens
Type: Byte-level BPE
Special tokens: 
