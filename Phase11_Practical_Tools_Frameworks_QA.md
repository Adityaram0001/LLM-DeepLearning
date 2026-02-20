# Phase 11: Practical Tools & Frameworks - Q&A

## Core Frameworks

### Q1: What is Hugging Face Transformers and why is it the most important LLM library?

**A:** Hugging Face Transformers is the de facto standard library for working with pre-trained language models, providing a unified API for thousands of models.

**Core abstractions:**
```python
from transformers import (
    AutoModel,              # Load any model architecture
    AutoTokenizer,          # Load matching tokenizer
    AutoModelForCausalLM,   # Decoder-only (GPT, LLaMA)
    AutoModelForSeq2SeqLM,  # Encoder-decoder (T5, BART)
    AutoModelForSequenceClassification,  # Classification head
    pipeline,               # High-level task abstraction
    Trainer,                # Training loop
    TrainingArguments,      # Training configuration
)
```

**Pipeline API (easiest way to use models):**
```python
from transformers import pipeline

# Sentiment analysis
classifier = pipeline("sentiment-analysis")
result = classifier("I love this product!")
# [{'label': 'POSITIVE', 'score': 0.9998}]

# Text generation
generator = pipeline("text-generation", model="meta-llama/Llama-3-8B-Instruct")
result = generator("Explain quantum computing:", max_new_tokens=200)

# Summarization
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
summary = summarizer(long_article, max_length=130)

# Question answering
qa = pipeline("question-answering")
result = qa(question="Where is Paris?", context="Paris is in France.")
```

**Loading models and tokenizers:**
```python
from transformers import AutoTokenizer, AutoModelForCausalLM

# Load tokenizer and model (auto-downloads from Hub)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3-8B")
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3-8B",
    torch_dtype=torch.float16,
    device_map="auto"  # Automatically distribute across GPUs
)

# Tokenize
inputs = tokenizer("Hello, world!", return_tensors="pt")
# {'input_ids': tensor([[128000, 9906, 11, 1917, 0]])}

# Generate
outputs = model.generate(**inputs, max_new_tokens=50)
text = tokenizer.decode(outputs[0])
```

**Hugging Face Hub:**
```
- 500K+ models available
- 100K+ datasets
- Spaces (demo apps)
- Model cards (documentation)
- Community-driven open science
```

---

### Q2: What is LangChain and when should you use it?

**A:** LangChain is a framework for building LLM-powered applications, particularly good for RAG, chains of operations, and agent workflows.

**Core concepts:**
```python
# 1. LLM wrappers
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o", temperature=0)

# 2. Prompt templates
from langchain.prompts import ChatPromptTemplate
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant specialized in {topic}"),
    ("human", "{question}")
])

# 3. Chains (sequential operations)
chain = prompt | llm | output_parser
result = chain.invoke({"topic": "physics", "question": "What is gravity?"})

# 4. RAG chain
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

vectorstore = FAISS.from_documents(docs, OpenAIEmbeddings())
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
answer = rag_chain.invoke("What is machine learning?")
```

**When to use LangChain:**
```
✓ RAG applications (document Q&A)
✓ Multi-step LLM pipelines
✓ Agent-based workflows
✓ Rapid prototyping
✓ Complex prompt management

✗ Simple API calls (use OpenAI SDK directly)
✗ Performance-critical production (overhead)
✗ When you need fine-grained control
```

---

### Q3: What are vector databases and how do they enable RAG?

**A:** Vector databases store and search high-dimensional embeddings for semantic similarity, the core infrastructure behind RAG.

**How vector search works:**
```
Indexing:
Document → Embedding model → [0.12, -0.34, 0.56, ...] → Store in DB

Querying:
Query → Embedding model → [0.15, -0.31, 0.52, ...] → Find similar vectors

Similarity metrics:
1. Cosine similarity: cos(θ) = A·B / (||A|| × ||B||)
2. Euclidean distance: ||A - B||₂
3. Dot product: A · B
```

**Major vector databases:**

| Database | Type | Key Feature | Best For |
|----------|------|-------------|----------|
| **FAISS** | Library | Facebook, fast, GPU support | Research, prototyping |
| **Pinecone** | Managed SaaS | Fully managed, scalable | Production, ease of use |
| **Weaviate** | Open-source | Hybrid search (vector + keyword) | Flexible deployments |
| **Chroma** | Open-source | Simple API, embedded mode | Prototyping, small scale |
| **Qdrant** | Open-source | Rust-based, fast | High-performance needs |
| **Milvus** | Open-source | Distributed, billion-scale | Large-scale deployments |
| **pgvector** | Extension | PostgreSQL extension | Existing Postgres infrastructure |

**RAG pipeline:**
```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

# 1. Load and chunk documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(documents)

# 2. Embed and store
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vectorstore = Chroma.from_documents(chunks, embeddings)

# 3. Retrieve
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
relevant_docs = retriever.invoke("What is attention mechanism?")

# 4. Generate (with retrieved context)
context = "\n".join([doc.page_content for doc in relevant_docs])
response = llm.invoke(f"Context: {context}\n\nQuestion: {query}")
```

---

### Q4: What are PEFT tools (LoRA, QLoRA) and how do you fine-tune LLMs in practice?

**A:** PEFT (Parameter-Efficient Fine-Tuning) tools let you customize LLMs with minimal hardware, using the `peft` and `trl` libraries.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

# Step 1: Load base model in 4-bit (QLoRA)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3-8B",
    quantization_config=bnb_config,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3-8B")

# Step 2: Configure LoRA
lora_config = LoraConfig(
    r=16,                           # Rank
    lora_alpha=32,                  # Scaling factor
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# trainable params: 41,943,040 || all params: 8,072,204,288 || trainable%: 0.52%

# Step 3: Train
training_args = SFTConfig(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    fp16=True,
    logging_steps=10,
    max_seq_length=2048,
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    tokenizer=tokenizer,
)
trainer.train()

# Step 4: Save and deploy
model.save_pretrained("my-fine-tuned-model")  # ~100 MB adapter
# To merge and deploy:
model = model.merge_and_unload()
```

---

### Q5: What are the main LLM inference engines and how do they compare?

**A:** Inference engines optimize LLM serving for speed and efficiency.

| Engine | Key Innovation | Best For |
|--------|---------------|----------|
| **vLLM** | PagedAttention, continuous batching | Production GPU serving |
| **llama.cpp** | CPU inference, GGUF quantization | Local/edge deployment |
| **Ollama** | Simple CLI, model management | Easy local inference |
| **TGI** | Hugging Face, optimized serving | HF integration |
| **TensorRT-LLM** | NVIDIA GPU optimization | Maximum NVIDIA GPU throughput |
| **MLX** | Apple Silicon optimization | Mac M-series inference |
| **ONNX Runtime** | Cross-platform, optimized | Mobile/edge deployment |

**vLLM example:**
```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-3-8B-Instruct")
sampling_params = SamplingParams(temperature=0.7, max_tokens=256)

outputs = llm.generate(["Explain quantum computing:"], sampling_params)
print(outputs[0].outputs[0].text)

# Key innovation: PagedAttention
# - Manages KV-cache like virtual memory pages
# - Shares KV-cache across requests for common prefix
# - 2-4× higher throughput than naive implementation
```

**Ollama (easiest local inference):**
```bash
# Install
curl -fsSL https://ollama.com/install.sh | sh

# Pull and run a model
ollama pull llama3:8b
ollama run llama3:8b "Explain neural networks"

# Python API
import ollama
response = ollama.chat(model='llama3:8b', messages=[
    {'role': 'user', 'content': 'Hello!'}
])
```

---

### Q6: What embedding models exist and how do you choose one?

**A:** Embedding models convert text to dense vectors for semantic search, clustering, and RAG.

**Top embedding models (2025):**

| Model | Dimensions | MTEB Score | Provider |
|-------|-----------|------------|----------|
| text-embedding-3-large | 3072 | ~64.6 | OpenAI |
| Voyage-3 | 1024 | ~67.1 | Voyage AI |
| Cohere embed-v3 | 1024 | ~66.3 | Cohere |
| BGE-large-v1.5 | 1024 | ~63.6 | BAAI (open) |
| E5-mistral-7b | 4096 | ~66.6 | Microsoft (open) |
| GTE-Qwen2-7B | 3584 | ~67.2 | Alibaba (open) |
| nomic-embed-text | 768 | ~62.4 | Nomic (open) |
| all-MiniLM-L6-v2 | 384 | ~56.0 | Sentence Transformers |

```python
# Using Sentence Transformers (open source)
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('BAAI/bge-large-en-v1.5')
embeddings = model.encode(["Hello world", "Hi there"])
similarity = embeddings[0] @ embeddings[1]  # Dot product

# Using OpenAI
from openai import OpenAI
client = OpenAI()
response = client.embeddings.create(
    input="Hello world",
    model="text-embedding-3-large"
)
embedding = response.data[0].embedding  # 3072-d vector
```

---

### Q7: What is Weights & Biases (W&B) and how does it help with LLM development?

**A:** W&B is an MLOps platform for experiment tracking, model monitoring, and dataset management — essential for any serious ML project.

```python
import wandb
from transformers import TrainingArguments

# Initialize project
wandb.init(project="llm-fine-tuning", name="lora-r16-alpha32")

# Log hyperparameters
wandb.config.update({
    "model": "llama-3-8b",
    "lora_r": 16,
    "learning_rate": 2e-4,
    "dataset": "my-custom-data",
})

# HuggingFace integration (automatic!)
training_args = TrainingArguments(
    report_to="wandb",  # ← Just this one line!
    # ... other training args
)

# Custom logging
wandb.log({
    "train_loss": 0.34,
    "eval_score": 0.87,
    "example_output": wandb.Html(generated_text)
})
```

**Key features:**
```
1. Experiment tracking: Compare runs, hyperparameters, metrics
2. Dashboards: Real-time training visualization
3. Artifacts: Version datasets and model checkpoints
4. Sweeps: Automated hyperparameter search
5. Tables: Log and visualize model predictions
6. Reports: Share findings with team
```

---

### Q8: What is Gradio and how do you build quick LLM demos?

**A:** Gradio creates web interfaces for ML models in minutes — perfect for demos and prototyping.

```python
import gradio as gr
from transformers import pipeline

# Load model
generator = pipeline("text-generation", model="meta-llama/Llama-3-8B-Instruct")

def chat(message, history):
    """Chat function for Gradio"""
    messages = []
    for user_msg, bot_msg in history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": bot_msg})
    messages.append({"role": "user", "content": message})
    
    response = generator(messages, max_new_tokens=256)
    return response[0]["generated_text"][-1]["content"]

# Create chat interface (ONE LINE!)
demo = gr.ChatInterface(
    chat,
    title="My LLM Assistant",
    description="Chat with LLaMA-3",
    theme="soft"
)

demo.launch()  # Opens browser with chat UI
```

---

### Q9: What is the OpenAI API and how do you use it effectively?

**A:** The OpenAI API provides access to GPT-4, embeddings, and other models via REST endpoints.

```python
from openai import OpenAI

client = OpenAI()  # Uses OPENAI_API_KEY env var

# Basic chat completion
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain transformers briefly."}
    ],
    temperature=0.7,
    max_tokens=500
)
print(response.choices[0].message.content)

# Structured output (JSON mode)
response = client.chat.completions.create(
    model="gpt-4o",
    response_format={"type": "json_object"},
    messages=[
        {"role": "system", "content": "Return JSON with keys: sentiment, confidence"},
        {"role": "user", "content": "I love this product!"}
    ]
)
# {"sentiment": "positive", "confidence": 0.98}

# Function calling (tool use)
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"}
            }
        }
    }
}]

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "What's the weather in Tokyo?"}],
    tools=tools
)
# Model decides to call get_weather(location="Tokyo")
```

**Cost optimization tips:**
```
1. Use gpt-4o-mini for simple tasks ($0.15/1M input vs $2.50 for gpt-4o)
2. Cache common queries
3. Use max_tokens to limit response length
4. Batch requests when possible
5. Use streaming for real-time feedback
6. Consider open-source alternatives for cost-sensitive applications
```

---

### Q10: What is a complete LLM application architecture?

**A:** A production LLM application combines many tools into a cohesive system:

```
┌──────────────────────────────────────────┐
│              User Interface              │
│  (Gradio / Streamlit / React Frontend)   │
└──────────────┬───────────────────────────┘
               │
┌──────────────▼───────────────────────────┐
│           API Layer (FastAPI)            │
│  - Input validation                      │
│  - Rate limiting                         │
│  - Authentication                        │
└──────────────┬───────────────────────────┘
               │
┌──────────────▼───────────────────────────┐
│        Application Logic                 │
│  ┌─────────────┐  ┌──────────────────┐   │
│  │ LangChain   │  │  Guardrails      │   │
│  │ chains/     │  │  (safety filter) │   │
│  │ agents      │  │                  │   │
│  └──────┬──────┘  └──────────────────┘   │
│         │                                │
│  ┌──────▼──────┐  ┌──────────────────┐   │
│  │ RAG         │  │  Prompt          │   │
│  │ retriever   │  │  management      │   │
│  └──────┬──────┘  └──────────────────┘   │
└─────────┼────────────────────────────────┘
          │
┌─────────▼──────────┐  ┌─────────────────┐
│   Vector DB        │  │   LLM Backend   │
│   (Pinecone/       │  │   (vLLM /       │
│    Chroma/FAISS)   │  │    OpenAI API / │
│                    │  │    Ollama)      │
└────────────────────┘  └─────────────────┘

Monitoring & Observability:
- W&B / MLflow for experiment tracking
- LangSmith for LLM chain tracing
- Prometheus + Grafana for infrastructure
```

---

**End of Phase 11 Q&A**

*This covers Hugging Face Transformers, LangChain, vector databases, PEFT/LoRA tooling, inference engines, embedding models, W&B, Gradio, OpenAI API, and production architecture.*
