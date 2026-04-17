# Gyan Yantra - Knowledge Instrument Chatbot
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.0-brightgreen.svg)](https://fastapi.tiangolo.com/)

## Overview

**Gyan Yantra** (Sanskrit: ज्ञान यन्त्र - Knowledge Instrument) is a production-ready, local-first AI chatbot application designed for document-based conversations, code assistance, and knowledge retrieval. It features a modern web interface with Retrieval-Augmented Generation (RAG), session memory, semantic search, and intelligent model routing.

Key capabilities:
- Upload and query documents (PDF, text, code files)
- Context-aware conversations with long-term memory
- Automatic code detection and specialized coding model usage
- Streaming responses with source attribution
- Per-session data isolation
- Optimized for resource-constrained environments (lightweight Ollama models)

```
┌─────────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Web Frontend      │    │   FastAPI API    │    │    Ollama       │
│ (HTML/JS/CSS)       │◄──►│ (RAG Pipeline)   │◄──►│ (Local LLMs)    │
│                     │    │                  │    │                 │
│ • Syntax Highlight  │    │ • Embeddings     │    │ • llama3.2:1b   │
│ • File Management   │    │ • Chunking       │    │ • qwen2.5-coder │
│ • Toggle Controls   │    │ • Similarity     │    │ • nomic-embed   │
└─────────────────────┘    └──────────────────┘    └─────────────────┘
         │                          │
         └──────────────┬───────────┘
                        │
             ┌──────────────────┐
             │   Storage (JSON) │
             │ • documents.json │
             │ • chunks.json    │
             │ • memory.json    │
             └──────────────────┘
```

## Features

| Feature | Description |
|---------|-------------|
| **RAG Pipeline** | Semantic document retrieval with chunking (800 tokens, 120 overlap), cosine similarity, top-3 docs |
| **Session Memory** | Persistent conversation context (top-2 relevant turns), max 50 turns/session |
| **Code Intelligence** | Automatic detection routes to coder model; supports 15+ languages |
| **File Support** | PDF (pypdf), text, code files; secure per-session isolation |
| **Streaming UI** | Real-time responses, Markdown rendering, syntax highlighting, copy-to-clipboard |
| **Model Routing** | General (llama3.2:1b) vs. Code (qwen2.5-coder:1.5b); configurable |
| **Data Controls** | Clear memory/files independently; auto-cleanup |
| **Responsive Design** | Mobile-friendly GOV.UK Design System styling |

## Prerequisites

- **Python 3.10+**
- **Ollama** (running on `http://127.0.0.1:11434`)
- **~4GB RAM** (lightweight models)

## Quickstart

1. **Clone/Navigate**:
   ```bash
   cd d:/Projects/Chat-bot
   ```

2. **Install Dependencies**:
   ```bash
   pip install fastapi uvicorn numpy requests pydantic[standard] pypdf
   ```

3. **Start Ollama Models** (in separate terminals):
   ```bash
   ollama pull llama3.2:1b      # General model (~1GB)
   ollama pull qwen2.5-coder:1.5b-base  # Code model (~1.5GB)
   ollama pull nomic-embed-text  # Embeddings (~500MB)
   ollama serve
   ```

4. **Run Server**:
   ```bash
   uvicorn run:app --host 127.0.0.1 --port 8000 --reload
   ```

5. **Open Browser**:
   ```
   http://127.0.0.1:8000
   ```

## Detailed Setup

### Ollama Models (Required)
```bash
# Minimal setup
ollama pull llama3.2:1b
ollama pull nomic-embed-text:latest

# Full setup (recommended)
ollama pull llama3.2:1b                    # General chat
ollama pull qwen2.5-coder:1.5b-base        # Code/debugging
ollama pull nomic-embed-text:latest        # Vector search
```

### Optional Dependencies
```bash
pip install pypdf                        # PDF support
pip install python-multipart             # File uploads (auto-included by FastAPI)
```

### Environment Configuration
Create `.env` (optional):
```
OLLAMA_HOST=http://127.0.0.1:11434
GENERAL_MODEL=llama3.2:1b
CODE_MODEL=qwen2.5-coder:1.5b-base
EMBED_MODEL=nomic-embed-text:latest
```

## Usage

1. **Upload Documents**: Click \"Upload File\" → Select PDF/text/code
2. **Toggle Modes**: Memory/File Retrieval (default: on)
3. **Chat**: Type queries; view sources/model used
4. **Manage Session**: Clear memory/files via buttons
5. **Copy Code**: Click copy buttons in code blocks

**Example Queries**:
```
\"Summarize this PDF\"
\"Fix the bug in my Python code\"
\"What does this function do?\" (with code uploaded)
\"Explain quantum computing\" (memory/general)
```

### API Endpoints
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/health` | GET | Ollama status |
| `/files` | GET | List session files |
| `/upload` | POST | Upload/index file |
| `/files/{id}` | DELETE | Delete file |
| `/memory/clear` | POST | Clear session memory |
| `/session/clear` | POST | Clear everything |
| `/chat` | POST | Streaming chat |

## Directory Structure

```
d:/Projects/Chat-bot/
├── run.py                 # Entry point (uvicorn runner)
├── main.py                # FastAPI app + RAG logic
├── TODO.md                # Development notes
├── templates/
│   ├── index.html         # Main UI
│   ├── script.js          # Client logic
│   └── style.css          # (Legacy/alternative styles)
├── assets/
│   ├── favicon.ico/png    # Branding
│   └── backup.zip         # Data backup
└── data/                  # Persistent storage
    ├── documents.json     # File metadata
    ├── document_chunks.json # Indexed chunks + embeddings
    ├── session_memory.json  # Conversation history
    └── uploads/           # Raw uploaded files
```

## Architecture Deep Dive

### RAG Pipeline
1. **Ingestion**: Chunk text → Ollama embeddings → JSON storage
2. **Retrieval**: Query embedding → Cosine similarity → Top-K chunks
3. **Generation**: Context + memory → Routed LLM → Stream response

### Code Routing
Detects via regex (imports, functions, symbols) + context; score ≥2 triggers coder model.

### Storage
- **Session Isolation**: UUID per browser tab
- **Limits**: 50 memory turns, auto-prune
- **Vector Store**: In-memory NumPy (JSON-backed)

## Performance & Optimization

- **Low-Spec Friendly**: 1-2GB models, no cloud deps
- **Chunking**: Smart overlap + natural breaks
- **Caching**: Embeddings pre-computed
- **Streaming**: NDJSON for real-time UI

## Troubleshooting

| Issue | Solution |
|-------|----------|
| \"Ollama not running\" | `ollama serve` in separate terminal |
| \"Embedding failed\" | Pull `nomic-embed-text:latest` |
| \"No PDF support\" | `pip install pypdf` |
| \"CORS errors\" | Runs on same origin (localhost) |
| \"Slow responses\" | Use smaller models (llama3.2:1b) |
| **Port 8000 busy** | `uvicorn run:app --port 8001` |

**Logs**: Check terminal for detailed errors.

## Development

```bash
# Install dev deps
pip install -r requirements.txt  # Create if needed

# Hot reload
uvicorn run:app --reload

# Lint
pip install ruff
ruff check .

# Tests (future)
pytest
```

## Contributing

1. Fork repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add some AmazingFeature'`)
4. Push (`git push origin feature/AmazingFeature`)
5. Open Pull Request

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file (create if absent).

## Acknowledgments

- [FastAPI](https://fastapi.tiangolo.com) - API framework
- [Ollama](https://ollama.com) - Local AI models
- [GOV.UK Design System](https://design-system.service.gov.uk/) - UI inspiration
- [Marked.js](https://marked.js.org/) - Markdown rendering

---

*Built for knowledge workers, developers, and learners. Deploy locally, own your data.*

