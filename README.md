# LexBot — Legal Document Q&A with Conversation Memory

A conversational RAG chatbot for legal document analysis built with **LangChain**, **Amazon Bedrock**, and **FAISS** — with full conversation memory for follow-up questions.

Upload any legal document → ask questions → get cited answers → ask follow-ups with context.

## Demo

![LexBot Termination Clause](screenshots/lexbot1.jpg)

![LexBot IP Rights Follow-up](screenshots/lexbot2.jpg)

## What Makes This Different

| Feature | DocBot (Project 1) | LexBot (Project 4) |
|---|---|---|
| RAG approach | Managed (Bedrock KB) | Code-first (LangChain LCEL) |
| Vector store | OpenSearch Serverless | FAISS (local, zero cost) |
| Memory | ❌ Stateless | ✅ ConversationBufferMemory |
| File input | S3 upload | Direct UI file upload |
| Follow-up questions | ❌ | ✅ Context-aware |
| Framework | Raw boto3 | LangChain chains |

---

## Architecture

```
User uploads PDF/TXT
        │
        ▼
PyPDFLoader / TextLoader
        │
        ▼
RecursiveCharacterTextSplitter (1000 chars, 200 overlap)
        │
        ▼
Amazon Titan Embeddings → FAISS Vector Store
        │
User asks question
        │
        ▼
ConversationalRetrievalChain
        ├── Retriever (FAISS similarity search, k=4)
        ├── ConversationBufferMemory (chat history)
        └── ChatBedrock (Nova Lite)
                │
                ▼
        Answer + Source citations
```

---

## Demo

*Screenshots coming soon*

---

## Project Structure

```
lexbot/
├── app.py                  # Streamlit UI
├── rag/
│   ├── pipeline.py         # LangChain RAG chain + memory
│   └── loader.py           # PDF/TXT document loader
├── sample_docs/
│   └── sample_nda.txt      # Sample NDA for testing
├── requirements.txt
└── README.md
```

---

## Setup

### Prerequisites
- Python 3.11+
- AWS CLI configured (`aws configure`)
- Amazon Bedrock access (Nova Lite + Titan Embeddings)

### Install

```bash
pip install -r requirements.txt
```

### Run

```bash
streamlit run app.py
```

Open browser at `http://localhost:8501`

---

## Usage

1. **Upload a document** — PDF, TXT, or Markdown via the sidebar
2. **Click "Analyze Document"** — LexBot chunks and indexes it
3. **Ask questions** — in natural language
4. **Ask follow-ups** — LexBot remembers the conversation context

### Example Conversation

```
You: What is the termination clause?
LexBot: The contract can be terminated by either party with 30 days written notice...

You: What happens to IP rights after that?
LexBot: Following the termination (as I mentioned above), all IP rights revert to...

You: Is there a non-compete?
LexBot: Yes, Section 5 contains a 12-month non-compete clause covering...
```

---

## Supported Document Types

- PDF (`.pdf`)
- Plain text (`.txt`)
- Markdown (`.md`)

---

## Cost

- **FAISS** — completely free, runs locally
- **Amazon Bedrock Nova Lite** — ~$0.0001 per query
- **Titan Embeddings** — ~$0.0001 per document indexed

Total cost for typical demo: < $0.01

---

## Author

Built by Atul Kumar as Project 4 in a GenAI/MLOps portfolio series.

- Project 1: [DocBot — RAG on Bedrock KB + CDK](https://github.com/atulkrsdevops/docbot-aws-bedrock)
- Project 2: [HRBot — LangChain + Bedrock Agent](https://github.com/atulkrsdevops/hrbot-aws-bedrock)
- Project 3: [MLOps Pipeline — CodePipeline + SageMaker](https://github.com/atulkrsdevops/mlops-pipeline-aws)
- Project 4: LexBot — LangChain RAG with Memory (this repo)
