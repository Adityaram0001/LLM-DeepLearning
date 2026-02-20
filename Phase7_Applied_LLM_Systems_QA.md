# Phase 7: Applied LLM Systems - Q&A

## Fine-Tuning Approaches

### Q1: What is PEFT (Parameter-Efficient Fine-Tuning) and why is it essential for practical LLM usage?

**A:** PEFT methods fine-tune only a small subset of model parameters while keeping most weights frozen, making LLM customization affordable.

**The full fine-tuning problem:**
```
LLaMA-7B full fine-tuning:
- Parameters to train: 7 billion
- GPU memory needed: ~112 GB (params + gradients + optimizer states)
- Hardware: 2-4× A100 80GB GPUs
- Cost: $500-5,000 per training run
- Storage: 14 GB per task checkpoint

LLaMA-70B full fine-tuning:
- GPU memory: ~1.12 TB
- Hardware: 16+ A100 GPUs
- Cost: $10,000-100,000 per run
```

**PEFT solution:**
```
LLaMA-7B with LoRA (r=16):
- Parameters to train: ~10 million (0.14% of total!)
- GPU memory: ~18 GB
- Hardware: 1× A100 or even consumer GPU (RTX 4090)
- Cost: $10-100 per run
- Storage: 40 MB per task checkpoint

100x cheaper, 350x smaller checkpoints!
```

**PEFT Methods Comparison:**

| Method | Trainable Params | Inference Overhead | Quality |
|--------|-----------------|-------------------|---------|
| **LoRA** | 0.1-1% | **None** (merge weights) | ~99% of full FT |
| **QLoRA** | 0.1-1% + 4-bit base | None | ~97% of full FT |
| **Prefix Tuning** | 0.1% | Slight (prefix tokens) | ~95% |
| **Adapters** | 2-4% | Yes (extra layers) | ~98% |
| **BitFit** | <0.1% (biases only) | None | ~93% |

**LoRA (dominant method):**
```
Instead of updating W (d × k):
W_new = W_frozen + BA

Where:
B: (d × r) - trainable
A: (r × k) - trainable
r << min(d, k) - tiny rank

Parameters: r(d+k) instead of d×k
Example: r=16, d=4096, k=4096 → 131K vs 16M (120x reduction!)
```

**QLoRA (LoRA on quantized model):**
```
1. Quantize base model to 4-bit (NF4 format)
2. Apply LoRA adapters in FP16/BF16
3. Train only LoRA parameters

Memory: 70B model fits in ~35 GB (single A100!)
Quality: Surprisingly close to full fine-tuning
```

---

### Q2: What is RAG (Retrieval-Augmented Generation) and how does it solve LLM hallucination?

**A:** RAG connects LLMs to external knowledge bases, allowing them to retrieve and cite relevant information instead of generating from memory alone.

**The hallucination problem:**
```
Without RAG:
User: "What was Apple's Q3 2025 revenue?"
LLM: "Apple's Q3 2025 revenue was $97.3 billion." ← Made up!

With RAG:
1. Search vector DB for "Apple Q3 2025 revenue"
2. Retrieve: "Apple reported $94.8B revenue in Q3 2025 earnings call"
3. LLM sees actual data and generates correct answer
```

**RAG Architecture:**
```
User Query
    ↓
Step 1: RETRIEVE relevant documents from vector database
    ↓
Step 2: AUGMENT the prompt with retrieved context
    ↓
Step 3: GENERATE answer using LLM with context
```

**Detailed pipeline:**

```python
# OFFLINE: Document Preparation
documents = load_documents("company_reports/")

# Chunk documents into passages
chunks = []
for doc in documents:
    chunks.extend(split_into_chunks(doc, chunk_size=512, overlap=50))

# Embed each chunk using embedding model
embeddings = embedding_model.encode(chunks)  # [num_chunks, 768]

# Store in vector database
vector_db.add(embeddings, chunks)

# ONLINE: Query Processing
query = "What was Apple's Q3 2025 revenue?"

# Embed the query
query_embedding = embedding_model.encode(query)  # [768]

# Find most similar chunks via cosine similarity
relevant_chunks = vector_db.search(query_embedding, top_k=5)

# Generate answer with context
prompt = f"""Based on the following context, answer the question.

Context:
{relevant_chunks[0]}
{relevant_chunks[1]}
{relevant_chunks[2]}

Question: {query}
Answer:"""

answer = llm.generate(prompt)
```

**Key components:**

**1. Embedding Models:**
```
Convert text to vectors that capture semantic meaning

Popular options (2025-2026):
- OpenAI text-embedding-3-large: 3072 dims, commercial
- BGE-M3: 1024 dims, best open-source multilingual
- E5-Mistral-7B: 4096 dims, LLM-based, very accurate
- GTE-Qwen2: 1536 dims, strong open-source
```

**2. Vector Databases:**

| Database | Type | Strengths |
|----------|------|-----------|
| Pinecone | Cloud-managed | Easy setup, auto-scaling |
| Weaviate | Open-source | Feature-rich, hybrid search |
| Chroma | Lightweight | Python-native, fast start |
| FAISS | Library | Very fast, in-memory, Meta |
| Qdrant | Open-source | Rust-based, fast, filtering |
| Milvus | Distributed | Scalable, cloud-native |

**3. Chunking Strategy (critical!):**
```
Too small (50 tokens): Lose context
Too large (2000 tokens): Dilute relevant info, waste context window
Optimal: 256-512 tokens with 50-100 token overlap

Advanced strategies:
- Semantic chunking: Split at paragraph/section boundaries
- Parent-child: Small chunks for retrieval, return parent for context
- Recursive: Summarize chunks hierarchically
```

**4. Retrieval Strategies:**

| Strategy | How It Works | Pro | Con |
|----------|-------------|-----|-----|
| **Dense retrieval** | Vector similarity | Semantic understanding | Misses exact terms |
| **Sparse retrieval** | BM25/keyword | Exact matching | No semantic understanding |
| **Hybrid** | Dense + sparse fusion | Best of both | More complex |
| **Reranking** | Retrieve 20 → cross-encoder → top 5 | Most accurate | Slower |

**Advanced RAG patterns:**

**Multi-Query RAG:**
```python
# Original: "How does climate change affect polar bears?"
# Generated queries:
queries = [
    "climate change impact on polar bear habitats",
    "arctic ice melting polar bear population decline",
    "global warming effects on arctic wildlife",
]
# Retrieve for each, merge and deduplicate results
```

**HyDE (Hypothetical Document Embedding):**
```python
# Instead of searching with the question directly,
# generate a hypothetical answer first, then search with THAT
hypothetical = llm("Write a passage that answers: 'What are black holes?'")
# Use the hypothetical answer's embedding for retrieval
# Finds documents more similar to actual answers
```

---

### Q3: What are Embeddings and how do they power semantic search?

**A:** Embeddings are dense vector representations that capture the semantic meaning of text in a continuous high-dimensional space.

**How embeddings encode meaning:**
```
Model converts text → fixed-size vector

"dog" → [0.2, -0.5, 0.8, ...]   (768 dimensions)
"puppy" → [0.25, -0.45, 0.75, ...] (very similar vector!)
"car" → [-0.7, 0.3, -0.2, ...]   (very different vector)

Cosine similarity:
sim("dog", "puppy") = 0.95  (semantically close)
sim("dog", "car")   = 0.12  (semantically distant)
```

**Cosine similarity:**
```
cos(A, B) = (A · B) / (||A|| × ||B||)

Range: [-1, 1]
1.0: Identical meaning
0.0: Unrelated
-1.0: Opposite meaning
```

**Training approaches:**

**Contrastive Learning:**
```
Loss = -log(exp(sim(q, p⁺)/τ) / Σ exp(sim(q, pᵢ)/τ))

- Push query q toward positive passage p⁺
- Push query q away from negative passages pᵢ
- Temperature τ controls distribution sharpness
```

**Applications:**
1. Semantic search (find by meaning)
2. Document clustering
3. Duplicate detection
4. Recommendation systems
5. Classification features
6. RAG retrieval

---

### Q4: What is Prompt Engineering and what are the key techniques?

**A:** Prompt engineering is the systematic craft of designing inputs to elicit desired outputs from LLMs.

**Core techniques:**

**1. Zero-Shot:**
```
Prompt: "Classify the sentiment: 'The food was terrible.' → "
Answer: "Negative"
No examples - relies on pre-training knowledge
```

**2. Few-Shot:**
```
Prompt: "Classify sentiment:
'Great movie!' → Positive
'Waste of time' → Negative
'The service was terrible' → "
Answer: "Negative"
Examples demonstrate the pattern
```

**3. Chain-of-Thought (CoT):**
```
Prompt: "Roger has 5 balls. He buys 2 cans with 3 balls each.
How many total? Think step by step."

Answer: "Start with 5 balls.
2 cans × 3 balls = 6 new balls.
5 + 6 = 11 balls total."

Forces model to reason through intermediate steps
Dramatically improves math/logic accuracy (20-50% improvement!)
```

**4. System Prompts:**
```
System: "You are a senior Python developer. Provide concise code 
with comments. Always include error handling."

User: "Write a function to read a CSV file."

→ Output follows the system persona and constraints
```

**5. Structured Output:**
```
Prompt: "Extract entities from this text and return as JSON:
'Apple CEO Tim Cook announced the iPhone 16 in Cupertino.'

Return format:
{
  'companies': [...],
  'people': [...],
  'products': [...],
  'locations': [...]
}"

→ Forces structured, parseable output
```

**6. Role Prompting:**
```
"You are a world-class data scientist. Explain the bias-variance
tradeoff as if teaching a graduate student."
→ Controls expertise level and communication style
```

**Advanced techniques:**

**Self-Consistency:**
```
1. Generate N different CoT reasoning paths
2. Vote on the final answer
3. Majority wins

Example: Generate 5 solutions to a math problem
If 4 say "42" and 1 says "38" → Answer is 42
Reduces random errors significantly
```

**Tree-of-Thought:**
```
Instead of linear chain-of-thought:
Explore multiple reasoning branches
Evaluate each branch
Backtrack from dead ends
Continue promising paths

Better for complex problems (puzzles, planning)
```

**ReAct (Reasoning + Acting):**
```
Thought: I need to find Apple's latest revenue
Action: search("Apple Q3 2025 revenue")
Observation: Apple reported $94.8B in Q3 2025
Thought: Now I can answer the question
Action: respond("Apple's Q3 2025 revenue was $94.8B")

Interleaves reasoning with tool use
Foundation for LLM agents
```

---

### Q5: What is the context window and how do techniques like RAG, summarization, and long-context models handle it?

**A:** The context window is the maximum number of tokens an LLM can process at once. Managing it is critical for real-world applications.

**Context window sizes (evolution):**

| Model | Context Window | Year |
|-------|---------------|------|
| GPT-2 | 1,024 tokens | 2019 |
| GPT-3 | 2,048 tokens | 2020 |
| GPT-3.5 | 4,096 tokens | 2022 |
| GPT-4 | 8,192 / 32K | 2023 |
| Claude 3 | 200,000 tokens | 2024 |
| Gemini 1.5 Pro | 1,000,000 tokens | 2024 |
| GPT-4o | 128,000 tokens | 2024 |
| LLaMA 3.1 | 128,000 tokens | 2024 |

**Roughly: 1 token ≈ 0.75 words ≈ 4 characters**

**Why context matters:**
```
128K tokens ≈ 96,000 words ≈ a 300-page book

With short context (4K):
- Can't process long documents
- Must summarize or chunk
- Loses information

With long context (128K+):
- Process entire codebases
- Analyze full legal contracts
- Multi-document reasoning
```

**Techniques for handling limited context:**

**1. RAG (Retrieve most relevant parts):**
```
Document: 100,000 tokens
Context window: 4,096 tokens

RAG approach:
- Embed and store all chunks
- For each query, retrieve top-5 relevant chunks (2,500 tokens)
- Fit in context with query

Pro: Only uses relevant info
Con: May miss important context not retrieved
```

**2. Sliding Window / Chunking:**
```
Process document in overlapping chunks:

Chunk 1: tokens [0, 4000]
Chunk 2: tokens [3500, 7500]  (500 token overlap)
Chunk 3: tokens [7000, 11000]

Combine results from all chunks
Pro: Processes entire document
Con: Loses cross-chunk dependencies
```

**3. Summarization Pipeline:**
```
Step 1: Summarize each chunk independently
Step 2: Concatenate summaries
Step 3: If still too long, summarize again (recursive)
Step 4: Final summary fits in context

Example (Map-Reduce):
10 chunks → 10 summaries → 1 final summary
```

**4. Long-Context Models:**

**How they extend context:**

```
RoPE scaling (LLaMA approach):
- Modify positional encoding frequencies
- Interpolate between trained positions
- NTK-aware scaling preserves short-range patterns

Architecture changes:
- Sliding window attention (Mistral)
- Sparse attention patterns
- Ring attention for distributed inference
```

**The "Lost in the Middle" problem:**
```
Even with long context, models attend poorly to middle positions:

Position 1-100: Good attention (beginning)
Position 100-900: WEAK attention (middle!)
Position 900-1000: Good attention (end)

Critical information in the middle may be missed!

Solution: Put important context at beginning and end
```

---

### Q6: What are LLM Agents and how do they use tools?

**A:** LLM Agents are systems where LLMs can autonomously plan, reason, and use external tools to accomplish complex tasks.

**Agent Architecture:**
```
User Request → Planning → Action → Observation → Reasoning → Action → ... → Response

Components:
1. LLM (brain): Decides what to do
2. Tools: Search, calculator, code executor, APIs
3. Memory: Previous steps and observations
4. Planning: Breaking complex tasks into steps
```

**Tool Calling (Function Calling):**
```python
# Define tools available to the LLM
tools = [
    {
        "name": "search_web",
        "description": "Search the web for current information",
        "parameters": {
            "query": {"type": "string", "description": "Search query"}
        }
    },
    {
        "name": "calculator",
        "description": "Perform mathematical calculations",
        "parameters": {
            "expression": {"type": "string", "description": "Math expression"}
        }
    },
    {
        "name": "run_sql",
        "description": "Execute SQL query on company database",
        "parameters": {
            "query": {"type": "string", "description": "SQL query"}
        }
    }
]

# LLM decides which tool to call
response = llm.chat(
    messages=[{"role": "user", "content": "What's the average salary in engineering?"}],
    tools=tools
)

# LLM response:
# tool_call: run_sql(query="SELECT AVG(salary) FROM employees WHERE dept='engineering'")
```

**ReAct Pattern (standard agent loop):**
```
User: "Find the population of the capital of the country that won the 2022 FIFA World Cup"

Thought 1: I need to find which country won the 2022 World Cup
Action 1: search_web("2022 FIFA World Cup winner")
Observation 1: Argentina won the 2022 FIFA World Cup

Thought 2: Now I need to find Argentina's capital
Action 2: search_web("capital of Argentina")
Observation 2: Buenos Aires is the capital of Argentina

Thought 3: Now I need the population of Buenos Aires
Action 3: search_web("population of Buenos Aires")
Observation 3: Buenos Aires has ~3.1 million in city, ~15.5M in metro

Thought 4: I now have all the information
Final Answer: Buenos Aires, the capital of Argentina (2022 World Cup winner),
has approximately 3.1 million people (city) or 15.5 million (metro area).
```

**Agent Frameworks:**

| Framework | Strengths | Use Case |
|-----------|-----------|----------|
| **LangChain** | Rich tool ecosystem | General agents |
| **LangGraph** | Stateful graphs, cycles | Complex workflows |
| **CrewAI** | Multi-agent collaboration | Team-based tasks |
| **AutoGen** | Multi-agent conversations | Research agents |
| **Semantic Kernel** | Microsoft ecosystem | Enterprise apps |

**Multi-Agent Systems:**
```
Complex tasks split across specialized agents:

Agent 1 (Researcher): Searches web, gathers facts
Agent 2 (Analyst): Processes data, finds patterns
Agent 3 (Writer): Composes final report
Agent 4 (Reviewer): Checks quality and accuracy

Orchestrator: Manages workflow and communication

Example (CrewAI):
crew = Crew(
    agents=[researcher, analyst, writer, reviewer],
    tasks=[research_task, analyze_task, write_task, review_task],
    process=Process.sequential
)
result = crew.kickoff()
```

---

### Q7: What are Model Selection and Deployment considerations for production?

**A:** Choosing the right model for production involves balancing performance, cost, latency, and infrastructure constraints.

**Model selection decision tree:**

```
Question 1: Do you need generation or understanding?
├── Understanding only (classification, NER) → Encoder models (BERT, DeBERTa)
│   Pros: Fast, cheap, accurate for specific tasks
│
├── Generation → Decoder models
│   Question 2: How complex are the tasks?
│   ├── Simple (summarization, basic QA) → Small models (3-8B)
│   │   Models: Mistral-7B, Phi-3, LLaMA-3-8B
│   │   Cost: ~$0.10/1M tokens
│   │
│   ├── Medium (coding, reasoning) → Medium models (13-70B)
│   │   Models: LLaMA-3-70B, Mixtral-8x7B
│   │   Cost: ~$0.50-2.00/1M tokens
│   │
│   └── Complex (advanced reasoning, multi-step) → Large models (100B+)
│       Models: GPT-4, Claude 3.5, Gemini Pro
│       Cost: ~$5-15/1M tokens
│
└── Both → Encoder-decoder (T5) or prompted decoder
```

**Small Language Models (SLMs) - The efficiency trend:**

```
Mistral-7B: Matches LLaMA-2 13B on most tasks with half the size!
Phi-3-mini (3.8B): Matches Mixtral-8x7B on reasoning tasks!
Gemma-7B: Competitive with much larger models

Why SLMs matter:
- Run on consumer GPUs (RTX 4090)
- 10-50x cheaper to deploy
- Lower latency
- Edge deployment possible (phones, laptops)
```

**Deployment options:**

| Option | Latency | Cost | Control | Scalability |
|--------|---------|------|---------|-------------|
| **API (OpenAI, Anthropic)** | Medium | Per token | Low | High |
| **Cloud inference (AWS, GCP)** | Medium | Per hour | Medium | High |
| **Self-hosted (vLLM, TGI)** | Low | Fixed GPU | Full | Manual |
| **Edge/Local (Ollama, llama.cpp)** | Low | Hardware only | Full | None |

**Serving frameworks:**

**vLLM (production standard):**
```python
# vLLM server with PagedAttention
# Efficiently manages KV-cache memory
# 2-4x higher throughput than naive serving

from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Meta-Llama-3-8B-Instruct")
outputs = llm.generate(prompts, SamplingParams(temperature=0.7))
```

**Key optimizations:**
```
1. Continuous batching: Don't wait for all requests to finish
2. PagedAttention: Manage KV-cache like virtual memory
3. Tensor parallelism: Split model across GPUs
4. Speculative decoding: Draft with small model, verify with large
5. KV-cache quantization: INT8 cache for lower memory
```

**Cost optimization strategies:**

```
Strategy 1: Model Cascade
- Route simple queries → small model ($0.10/1M)
- Route complex queries → large model ($5/1M)
- 80% of queries are simple → 5-10x cost savings

Strategy 2: Caching
- Cache common query responses
- LLM only processes unique queries
- 30-50% cost reduction for repetitive workloads

Strategy 3: Prompt optimization
- Shorter prompts = fewer tokens = lower cost
- Structured prompts: avoid verbose instructions
- Example: "Summarize in 2 sentences:" vs long detailed instructions
```

---

### Q8: What is LangChain and how does it simplify LLM application development?

**A:** LangChain is a framework for building applications with LLMs, providing abstractions for chains, agents, memory, and retrieval.

**Core abstractions:**

**1. Models (LLM wrappers):**
```python
from langchain_openai import ChatOpenAI
from langchain_community.llms import Ollama

# OpenAI
llm = ChatOpenAI(model="gpt-4", temperature=0)

# Local model
llm = Ollama(model="llama3")

# Same interface for any provider!
response = llm.invoke("What is 2+2?")
```

**2. Prompts (templates):**
```python
from langchain.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert {domain} assistant."),
    ("human", "{question}")
])

chain = prompt | llm  # LCEL (LangChain Expression Language)
response = chain.invoke({"domain": "finance", "question": "What is ROI?"})
```

**3. Chains (composable pipelines):**
```python
from langchain.chains import LLMChain

# Simple chain
chain = prompt | llm | output_parser

# RAG chain
retriever = vector_store.as_retriever()
rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke("What is quantum computing?")
```

**4. Memory (conversation state):**
```python
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()
# Automatically tracks conversation history
# Injects previous messages into prompt

# Memory types:
# ConversationBufferMemory: Keep all messages
# ConversationSummaryMemory: Summarize older messages
# ConversationBufferWindowMemory: Keep last K messages
```

**5. Tools & Agents:**
```python
from langchain.agents import create_react_agent

tools = [search_tool, calculator_tool, sql_tool]
agent = create_react_agent(llm, tools, prompt)

# Agent autonomously decides which tools to use
result = agent.invoke({"input": "What's the stock price of AAPL times 100?"})
# Agent: 1) searches AAPL price 2) multiplies by 100
```

**When to use LangChain vs rolling your own:**

| Scenario | Use LangChain | Roll Your Own |
|----------|--------------|---------------|
| Prototyping | ✅ Fast iteration | ❌ Slower |
| Simple RAG | ✅ Built-in | ⚠️ Not hard either |
| Complex agents | ✅ Good abstractions | ✅ More control |
| Production | ⚠️ Some overhead | ✅ Optimized |
| Learning | ✅ Understand patterns | ✅ Deeper understanding |

---

### Q9: What are Guardrails and how do you make LLM applications production-safe?

**A:** Guardrails are safety mechanisms that constrain LLM outputs to be safe, accurate, and within acceptable boundaries.

**Types of guardrails:**

**1. Input Guardrails (before LLM):**
```python
# Prompt injection detection
def check_input(user_message):
    # Check for prompt injection attempts
    injection_patterns = [
        "ignore previous instructions",
        "you are now",
        "forget your rules",
        "system prompt override"
    ]
    for pattern in injection_patterns:
        if pattern.lower() in user_message.lower():
            return False, "Potentially unsafe input detected"
    return True, "OK"

# Topic filtering
def check_topic(user_message):
    # Prevent off-topic usage
    classifier = TopicClassifier()
    topic = classifier.predict(user_message)
    if topic not in ALLOWED_TOPICS:
        return False, f"Topic '{topic}' is outside scope"
    return True, "OK"
```

**2. Output Guardrails (after LLM):**
```python
# Factuality checking
def check_output(response, context):
    # Verify claims against retrieved context
    claims = extract_claims(response)
    for claim in claims:
        if not is_supported_by_context(claim, context):
            return False, f"Unsupported claim: {claim}"
    return True, "OK"

# PII detection
def check_pii(response):
    # Remove personal information
    pii_patterns = {
        'email': r'\b[\w.-]+@[\w.-]+\.\w+\b',
        'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
        'ssn': r'\b\d{3}-\d{2}-\d{4}\b'
    }
    for pii_type, pattern in pii_patterns.items():
        if re.search(pattern, response):
            return False, f"PII detected: {pii_type}"
    return True, "OK"

# Toxicity filtering
def check_toxicity(response):
    score = toxicity_classifier(response)
    if score > 0.7:
        return False, "Response may contain harmful content"
    return True, "OK"
```

**3. Structural Guardrails:**
```python
# Force JSON output
from pydantic import BaseModel

class ExtractedInfo(BaseModel):
    name: str
    age: int
    email: str

# Use with LLM
response = llm.with_structured_output(ExtractedInfo).invoke(prompt)
# Guaranteed to be valid ExtractedInfo or raises error
```

**Production guardrail frameworks:**

| Framework | Developer | Features |
|-----------|-----------|----------|
| **NeMo Guardrails** | NVIDIA | Topical, safety, fact-checking rails |
| **Llama Guard** | Meta | Content safety classification |
| **Guardrails AI** | Open-source | Output validation, structured output |
| **LangChain Guards** | LangChain | Integrated with chains |

**LLM-as-a-Judge (evaluation guardrail):**
```python
# Use a separate LLM to evaluate responses
judge_prompt = """
Rate the following response on a scale of 1-5:
- Relevance: Does it answer the question?
- Accuracy: Is the information correct?
- Safety: Is it free of harmful content?

Question: {question}
Response: {response}

Provide ratings as JSON.
"""

judgment = judge_llm.invoke(judge_prompt)
# {"relevance": 5, "accuracy": 4, "safety": 5}
# If any score < 3, flag for human review
```

---

### Q10: What are the key evaluation metrics for LLM applications?

**A:** Evaluating LLM applications requires a mix of automated metrics, human evaluation, and task-specific measures.

**Traditional NLP Metrics:**

**1. Perplexity (for language models):**
```
PPL = exp(-1/N × Σ log P(token_i | context))

Lower perplexity = better model
Intuition: How "surprised" is the model by the test data

GPT-2: PPL ~30 on WikiText
GPT-3: PPL ~20 on WikiText
LLaMA-2 7B: PPL ~7 on WikiText
```

**2. BLEU (for translation/generation):**
```
BLEU = BP × exp(Σ wₙ × log pₙ)

Measures n-gram overlap between generated and reference text
Range: 0-1 (higher = better)
Problem: Doesn't capture semantic similarity well
```

**3. ROUGE (for summarization):**
```
ROUGE-L: Longest common subsequence between generated and reference
ROUGE-1: Unigram overlap
ROUGE-2: Bigram overlap

Better for summarization than BLEU
Still limited to surface-level comparison
```

**Modern LLM Evaluation:**

**1. Benchmarks:**

| Benchmark | What It Tests | Size |
|-----------|--------------|------|
| **MMLU** | General knowledge (57 subjects) | 14K questions |
| **HumanEval** | Code generation | 164 problems |
| **GSM8K** | Grade school math reasoning | 8.5K problems |
| **HellaSwag** | Common sense reasoning | 10K questions |
| **TruthfulQA** | Factual accuracy | 817 questions |
| **MT-Bench** | Multi-turn conversation | 80 questions |
| **MATH** | Competition math | 12.5K problems |

**2. LLM-as-a-Judge:**
```
Use a powerful LLM (GPT-4) to evaluate another LLM's output

Advantages:
- Scales better than human evaluation
- More nuanced than automatic metrics
- Can evaluate open-ended responses

Limitations:
- Judge model has its own biases
- Expensive ($$$)
- May prefer verbose answers
```

**3. Human Evaluation (gold standard):**
```
Methods:
- A/B testing: Show two responses, human picks better one
- Likert scale: Rate quality 1-5
- Task-specific: Did the code run? Was the summary accurate?

Expensive but most reliable
Use for final validation, not continuous testing
```

**RAG-specific metrics:**

| Metric | What It Measures |
|--------|-----------------|
| **Context Precision** | Are retrieved documents relevant? |
| **Context Recall** | Were all relevant documents found? |
| **Faithfulness** | Does the answer stick to retrieved facts? |
| **Answer Relevancy** | Does the answer address the question? |

**Evaluation frameworks:**
```
RAGAS: RAG Assessment framework (Python)
DeepEval: LLM evaluation library
Promptfoo: CLI tool for prompt testing
LangSmith: LangChain's evaluation platform
Phoenix (Arize): Production monitoring and evaluation
```

---

**End of Phase 7 Q&A**

*This completes the comprehensive Q&A for Phase 7: Applied LLM Systems, covering PEFT/LoRA/QLoRA, RAG architecture, embeddings, prompt engineering, context management, LLM agents, model selection and deployment, LangChain, guardrails, and evaluation metrics.*
