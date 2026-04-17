# Gati Billing System

## Overview

The Gati Billing System is a sophisticated, self-hosted Retrieval-Augmented Generation (RAG) chatbot application designed specifically for billing document analysis, invoice processing, and financial query resolution. Built with FastAPI and powered by local Ollama language models, it provides secure, private document upload, intelligent retrieval, and conversational querying capabilities tailored for billing workflows.

Key use cases include:
- Uploading and querying PDF invoices and billing statements
- Extracting key financial data through natural language questions
- Session-based memory for ongoing billing discussions
- Code generation for billing script automation
- Retrieval of relevant document chunks with similarity scoring

The system supports text files, PDFs, and code files, with automatic chunking, embedding generation, and cosine similarity-based retrieval. All data remains local, ensuring compliance with data privacy regulations.

## Features

- **Document Upload and Indexing**: Secure upload of PDFs, text files, and code with automatic text extraction and embedding
- **RAG Pipeline**: Intelligent retrieval of top-K relevant document chunks using cosine similarity
- **Session Memory**: Persistent conversation history with relevance-based retrieval
- **Model Routing**: Automatic detection of coding intent to switch between general (llama3.2:1b) and code (qwen2.5-coder:1.5b) models
- **Streaming Responses**: Real-time chat with syntax-highlighted code blocks and source citations
- **Professional UI**: Responsive GOV.UK-inspired interface with file management, toggles, and copy functionality
- **Persistent Storage**: JSON-based storage for documents, chunks, and memory with atomic writes
- **PDF Support**: Native PDF text extraction via pypdf
- **Multi-format Support**: Handles invoices, statements, code scripts, and structured data files

## Quick Start

### Prerequisites
- Python 3.10+
- Ollama installed and running (`ollama serve`)
- Required models pulled:
  ```
  ollama pull llama3.2:1b
  ollama pull qwen2.5-coder:1.5b-base  
  ollama pull nomic-embed-text:latest
  ```

### Installation
```bash
# Clone or navigate to project directory
cd d:/Projects/Chat-bot

# Install Python dependencies
pip install fastapi uvicorn pydantic numpy requests pypdf

# Start Ollama (if not running)
ollama serve
```

### Run the Application
```bash
# Development with auto-reload
uvicorn main:app --host 127.0.0.1 --port 8000 --reload

# Or use provided runner
python run.py
```

Open `http://127.0.0.1:8000` in your browser.

## Configuration

Environment variables and constants in `main.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama API endpoint |
| `GENERAL_MODEL` | `llama3.2:1b` | Primary chat model |
| `CODE_MODEL` | `qwen2.5-coder:1.5b-base` | Code generation model |
| `EMBED_MODEL` | `nomic-embed-text:latest` | Embedding model |
| `CHUNK_SIZE` | `800` | Text chunk size for embedding |
| `TOP_K_DOCS` | `3` | Max retrieved documents |
| `TOP_K_MEMORY` | `2` | Max retrieved memory turns |

## Usage

### 1. Upload Billing Documents
- Click **Upload File** and select PDF invoices, text statements, or billing CSVs
- Files are automatically chunked, embedded, and indexed per session
- View uploaded files in the files panel with delete functionality

### 2. Query Documents
```
Examples:
- "What is the total amount on invoice #12345?"
- "List all payments from Q1 2024"
- "Summarize outstanding invoices for Client X"
- "Generate Python code to parse this CSV billing data"
```

### 3. Controls
- **Memory Mode**: Toggle conversation history retrieval
- **File Retrieval Mode**: Toggle document-based RAG
- **Clear Memory**: Reset conversation history (files preserved)
- **Clear Session**: Reset everything for new billing session

### 4. Response Features
- Real-time streaming with typing indicator
- Source citations showing document chunks and scores
- Syntax-highlighted code blocks with copy buttons
- Model metadata (used model, retrieval stats)

## Architecture

```
┌─────────────────┐    ┌──────────────────┐
│   Web Browser   │───▶│   FastAPI Server │
│  (HTML/JS/CSS)  │    │     (main.py)    │
└─────────────────┘    └────────┬─────────┘
                               │
                    ┌──────────▼──────────┐
                    │     Ollama API      │
                    │ llama3.2 / qwen2.5  │
                    └────────┬────────────┘
                             │
                    ┌────────▼──────────┐
                    │  Embeddings &     │
                    │ Cosine Similarity │
                    └────────┬──────────┘
                             │
                    ┌────────▼──────────┐
                    │ JSON Storage      │
                    │ documents.json    │
                    │ chunks.json       │
                    │ memory.json       │
                    └──────────────────┘
```

**Data Flow**:
1. User uploads billing PDF → Text extraction → Chunking → Embedding → JSON storage
2. User asks question → Query embedding → Similarity search → Context assembly
3. Context + chat history → Ollama → Streaming response with sources

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Chat UI |
| `GET` | `/health` | Ollama connectivity check |
| `GET` | `/files` | List session files |
| `POST` | `/upload` | Upload and index file |
| `DELETE` | `/files/{id}` | Delete file |
| `POST` | `/memory/clear` | Clear session memory |
| `POST` | `/session/clear` | Clear entire session |
| `POST` | `/chat` | Streaming chat (NDJSON) |

## Directory Structure

```
d:/Projects/Chat-bot/
├── main.py              # FastAPI application (core)
├── run.py               # Legacy runner (optional)
├── README.md            # This file
├── TODO.md              # Task tracking
├── assets/              # Favicon and static assets
├── data/                # Persistent storage
│   ├── documents.json   # File metadata
│   ├── document_chunks.json # Indexed chunks + embeddings
│   ├── session_memory.json # Chat history + embeddings
│   └── uploads/         # Raw uploaded files
└── templates/           # Client-side UI
    ├── index.html       # Main chat interface
    ├── script.js        # Frontend logic
    └── style.css        # GOV.UK styling
```

## Billing Workflows

### Invoice Analysis Session
```
1. Upload multiple PDF invoices
2. Ask: "Show me all invoices over $5000 from last month"
3. Review cited document chunks
4. Follow-up: "Generate CSV export script for these results"
5. Copy generated Python code
```

### Vendor Reconciliation
```
1. Upload bank statements + vendor invoices
2. Query: "Which vendor invoices remain unpaid?"
3. Toggle memory mode for multi-turn analysis
4. Clear session when done
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Ollama service not running" | `ollama serve` in new terminal |
| PDF upload fails | `pip install pypdf` |
| No response | Check `ollama list`; pull required models |
| Embeddings slow | Reduce `CHUNK_SIZE` in main.py |
| UI not loading | `uvicorn main:app --reload --host 0.0.0.0` |

**Logs**: Check terminal for FastAPI/Ollama errors.

## Performance Notes

- **Optimized for low-spec hardware**: 1B parameter models, numpy vector ops
- **Storage**: Embeddings (~1.5KB/chunk) scale linearly with documents
- **Concurrent users**: Single-instance suitable for 1-5 users

## Contributing

1. Fork and clone repository
2. Install dev dependencies: `pip install -r requirements.txt` (create if needed)
3. Run with reload: `uvicorn main:app --reload`
4. Submit pull requests

## License

MIT License - see `LICENSE` file or contact maintainer.

---

*Built for Gati billing operations with privacy-first local processing.*

