import os
import re
import json
import uuid
import shutil
import mimetypes
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import requests
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

try:
    from pypdf import PdfReader
    PDF_AVAILABLE = True
except Exception:
    PDF_AVAILABLE = False


app = FastAPI()
templates = Jinja2Templates(directory="templates")

OLLAMA_HOST = "http://127.0.0.1:11434"
CHAT_ENDPOINT = f"{OLLAMA_HOST}/api/chat"
EMBED_ENDPOINT = f"{OLLAMA_HOST}/api/embeddings"

GENERAL_MODEL = "llama3.2:1b"
CODE_MODEL = "qwen2.5-coder:1.5b-base"
EMBED_MODEL = "nomic-embed-text:latest"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"

DOCUMENTS_FILE = DATA_DIR / "documents.json"
DOC_CHUNKS_FILE = DATA_DIR / "document_chunks.json"
SESSION_MEMORY_FILE = DATA_DIR / "session_memory.json"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K_DOCS = 3
TOP_K_MEMORY = 2
MAX_RECENT_TURNS = 6
MAX_SESSION_TURNS = 50
MAX_EMBED_TEXT = 2500

SUPPORTED_TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".json", ".html", ".css",
    ".java", ".c", ".cpp", ".sh", ".yml", ".yaml", ".xml", ".sql"
}
SUPPORTED_PDF_EXTENSIONS = {".pdf"}
CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".json", ".html", ".css", ".java", ".c", ".cpp",
    ".sh", ".xml", ".yml", ".yaml", ".sql"
}


def ensure_storage():
    DATA_DIR.mkdir(exist_ok=True)
    UPLOADS_DIR.mkdir(exist_ok=True)

    defaults = [
        (DOCUMENTS_FILE, []),
        (DOC_CHUNKS_FILE, []),
        (SESSION_MEMORY_FILE, {})
    ]
    for path, default in defaults:
        if not path.exists():
            with open(path, "w", encoding="utf-8") as f:
                json.dump(default, f)


ensure_storage()


def load_json(file_path: Path, default):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def save_json(file_path: Path, data):
    tmp_path = file_path.with_suffix(file_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp_path, file_path)


class ChatRequest(BaseModel):
    prompt: str
    session_id: str
    memory_mode: bool = True
    retrieval_mode: bool = True


class SessionRequest(BaseModel):
    session_id: str


def check_ollama():
    try:
        requests.get(OLLAMA_HOST, timeout=2)
        return True, None
    except requests.exceptions.ConnectionError:
        return False, "Ollama service is not running. Please start Ollama."
    except Exception as e:
        return False, f"Ollama connection failed: {str(e)}"


def embed_text(text: str) -> List[float]:
    text = text[:MAX_EMBED_TEXT]

    try:
        r = requests.post(
            EMBED_ENDPOINT,
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=120
        )
        r.raise_for_status()
        data = r.json()
        if "embedding" in data:
            return data["embedding"]
    except Exception:
        pass

    try:
        r = requests.post(
            f"{OLLAMA_HOST}/api/embed",
            json={"model": EMBED_MODEL, "input": text},
            timeout=120
        )
        r.raise_for_status()
        data = r.json()
        if "embeddings" in data and data["embeddings"]:
            return data["embeddings"][0]
    except Exception as e:
        raise RuntimeError(f"Embedding failed: {str(e)}")

    raise RuntimeError("Embedding failed: unsupported Ollama embedding response")


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    a = np.array(vec1, dtype=np.float32)
    b = np.array(vec2, dtype=np.float32)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def top_k_similar(query_embedding: List[float], items: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    scored = []
    for item in items:
        emb = item.get("embedding")
        if not emb:
            continue
        score = cosine_similarity(query_embedding, emb)
        obj = dict(item)
        obj["score"] = score
        scored.append(obj)

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def is_code_file(filename: str) -> bool:
    return Path(filename).suffix.lower() in CODE_EXTENSIONS


def extract_text_from_pdf(file_path: Path) -> str:
    if not PDF_AVAILABLE:
        raise RuntimeError("PDF support is not available. Install pypdf.")
    reader = PdfReader(str(file_path))
    parts = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n".join(parts).strip()


def extract_text_from_file(file_path: Path, original_filename: str) -> str:
    ext = Path(original_filename).suffix.lower()

    if ext in SUPPORTED_PDF_EXTENSIONS:
        return extract_text_from_pdf(file_path)

    if ext in SUPPORTED_TEXT_EXTENSIONS:
        return file_path.read_text(encoding="utf-8", errors="ignore")

    raise RuntimeError(f"Unsupported file type: {ext}")


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]

        if end < n:
            natural_break = max(
                chunk.rfind("\n\n"),
                chunk.rfind("\n"),
                chunk.rfind(". "),
                chunk.rfind(" "),
                chunk.rfind("}")
            )
            if natural_break > chunk_size // 2:
                end = start + natural_break
                chunk = text[start:end]

        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)

        if end >= n:
            break
        start = max(end - overlap, start + 1)

    return chunks


def load_documents():
    return load_json(DOCUMENTS_FILE, [])


def save_documents(data):
    save_json(DOCUMENTS_FILE, data)


def load_doc_chunks():
    return load_json(DOC_CHUNKS_FILE, [])


def save_doc_chunks(data):
    save_json(DOC_CHUNKS_FILE, data)


def load_session_memory():
    return load_json(SESSION_MEMORY_FILE, {})


def save_session_memory(data):
    save_json(SESSION_MEMORY_FILE, data)


def add_memory_turn(session_id: str, role: str, content: str):
    content = (content or "").strip()
    if not content:
        return

    memory = load_session_memory()
    if session_id not in memory:
        memory[session_id] = {"turns": []}

    emb = embed_text(content)

    memory[session_id]["turns"].append({
        "id": str(uuid.uuid4()),
        "role": role,
        "content": content,
        "embedding": emb,
        "timestamp": datetime.utcnow().isoformat()
    })

    if len(memory[session_id]["turns"]) > MAX_SESSION_TURNS:
        memory[session_id]["turns"] = memory[session_id]["turns"][-MAX_SESSION_TURNS:]

    save_session_memory(memory)


def get_recent_turns(session_id: str, limit: int = MAX_RECENT_TURNS):
    memory = load_session_memory()
    return memory.get(session_id, {}).get("turns", [])[-limit:]


def retrieve_relevant_memory(session_id: str, query_embedding: List[float], k: int = TOP_K_MEMORY):
    memory = load_session_memory()
    turns = memory.get(session_id, {}).get("turns", [])

    filtered = []
    for turn in turns:
        text = (turn.get("content") or "").strip()
        if len(text) < 8:
            continue
        filtered.append(turn)

    return top_k_similar(query_embedding, filtered, k)


def clear_session_memory_only(session_id: str):
    memory = load_session_memory()
    if session_id in memory:
        del memory[session_id]
    save_session_memory(memory)


def clear_session_everything(session_id: str):
    documents = load_documents()
    doc_chunks = load_doc_chunks()

    to_delete = [d for d in documents if d.get("session_id") == session_id]
    to_delete_ids = {d["id"] for d in to_delete}

    for doc in to_delete:
        stored_name = doc.get("stored_name")
        if stored_name:
            path = UPLOADS_DIR / stored_name
            if path.exists():
                try:
                    path.unlink()
                except Exception:
                    pass

    documents = [d for d in documents if d.get("session_id") != session_id]
    doc_chunks = [c for c in doc_chunks if c.get("session_id") != session_id and c.get("document_id") not in to_delete_ids]

    save_documents(documents)
    save_doc_chunks(doc_chunks)
    clear_session_memory_only(session_id)


def retrieve_relevant_docs(session_id: str, query_embedding: List[float], k: int = TOP_K_DOCS):
    chunks = load_doc_chunks()
    session_chunks = [c for c in chunks if c.get("session_id") == session_id]
    return top_k_similar(query_embedding, session_chunks, k)


CODE_INTENT_PATTERNS = [
    r"```[\s\S]*?```",
    r"\bdef\s+\w+\(",
    r"\bclass\s+\w+",
    r"\bimport\s+\w+",
    r"\bfrom\s+\w+\s+import\b",
    r"\bfunction\s+\w+\(",
    r"\bconst\s+\w+\s*=",
    r"\blet\s+\w+\s*=",
    r"\bvar\s+\w+\s*=",
    r"#include\s*<",
    r"\bpublic\s+static\s+void\s+main\b",
    r"\bSELECT\b.+\bFROM\b",
    r"\bCREATE\s+TABLE\b",
    r"\bINSERT\s+INTO\b",
    r"<html[\s>]",
    r"</\w+>",
    r"{\s*$",
    r";\s*$"
]

CODE_REQUEST_PHRASES = [
    "write code", "generate code", "fix this code", "debug this code", "debug",
    "refactor", "convert this code", "return only code", "improve this code",
    "optimize this code", "syntax error", "implement", "build a function",
    "create a script", "give me code", "complete this function",
    "rewrite this function", "make this program", "write a program"
]


def detect_code_intent(prompt: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    text = prompt or ""
    lowered = text.lower()

    score = 0
    reasons = []

    for pattern in CODE_INTENT_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE):
            score += 2
            reasons.append(f"pattern:{pattern}")
            break

    for phrase in CODE_REQUEST_PHRASES:
        if phrase in lowered:
            score += 2
            reasons.append(f"phrase:{phrase}")

    lines = text.splitlines()
    indented_code_like = sum(
        1 for line in lines
        if re.match(r"^\s{2,}(def |return |if |for |while |class |console\.log|print\()", line)
    )
    if indented_code_like >= 1:
        score += 1
        reasons.append("indented_code_like")

    symbols = sum(text.count(sym) for sym in ["{", "}", ";", "=>", "::", "()", "[]"])
    if symbols >= 4:
        score += 1
        reasons.append("many_code_symbols")

    code_doc_hits = sum(1 for d in retrieved_docs if d.get("is_code"))
    if code_doc_hits >= 2:
        score += 1
        reasons.append("code_docs_context")

    use_code = score >= 2
    return {"use_code_model": use_code, "score": score, "reasons": reasons}


def format_doc_context(doc_hits: List[Dict[str, Any]]) -> str:
    if not doc_hits:
        return ""
    parts = []
    for i, hit in enumerate(doc_hits, 1):
        parts.append(
            f"[Document {i} | {hit.get('filename', 'unknown')} | chunk {hit.get('chunk_index', '?')}]\n"
            f"{hit.get('text', '').strip()}"
        )
    return "\n\n".join(parts)


def format_memory_context(memory_hits: List[Dict[str, Any]]) -> str:
    if not memory_hits:
        return ""
    parts = []
    for i, hit in enumerate(memory_hits, 1):
        parts.append(f"[Memory {i} | {hit.get('role', 'unknown')}]\n{hit.get('content', '').strip()}")
    return "\n\n".join(parts)


def build_messages(prompt: str, session_id: str, doc_hits: List[Dict[str, Any]], memory_hits: List[Dict[str, Any]], use_code_model: bool, memory_mode: bool, retrieval_mode: bool):
    system_prompt = (
        "This system is named Gyan Yantra (Knowledge Instrument). "
        "It is here to help the user with questions and help them learn about what they ask."
    )

    messages = [{"role": "system", "content": system_prompt}]

    if retrieval_mode:
        doc_context = format_doc_context(doc_hits)
        if doc_context:
            messages.append({"role": "system", "content": "Relevant uploaded file context:\n\n" + doc_context})

    if memory_mode:
        memory_context = format_memory_context(memory_hits)
        if memory_context:
            messages.append({"role": "system", "content": "Relevant session memory:\n\n" + memory_context})

    recent_turns = get_recent_turns(session_id) if memory_mode else []
    for turn in recent_turns:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": prompt})
    return messages


def build_sources_payload(doc_hits: List[Dict[str, Any]], memory_hits: List[Dict[str, Any]], retrieval_mode: bool, memory_mode: bool) -> List[Dict[str, Any]]:
    sources = []

    if retrieval_mode:
        for hit in doc_hits:
            sources.append({
                "type": "document",
                "filename": hit.get("filename", "unknown"),
                "chunk_index": hit.get("chunk_index"),
                "score": round(hit.get("score", 0.0), 4),
                "preview": (hit.get("text", "")[:180] + "...") if len(hit.get("text", "")) > 180 else hit.get("text", "")
            })

    if memory_mode:
        for hit in memory_hits:
            sources.append({
                "type": "memory",
                "role": hit.get("role", "unknown"),
                "score": round(hit.get("score", 0.0), 4),
                "preview": (hit.get("content", "")[:180] + "...") if len(hit.get("content", "")) > 180 else hit.get("content", "")
            })

    return sources


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health():
    ok, err = check_ollama()
    if ok:
        return {"status": "ok"}
    return JSONResponse({"status": "error", "message": err}, status_code=503)


@app.get("/files")
async def list_files():
    return {"files": load_documents()}


@app.post("/upload")
async def upload_file(file: UploadFile = File(...), session_id: str = Form(...)):
    ok, err = check_ollama()
    if not ok:
        return JSONResponse({"error": err}, status_code=503)

    original_name = file.filename or "uploaded_file"
    ext = Path(original_name).suffix.lower()

    if ext not in SUPPORTED_TEXT_EXTENSIONS and ext not in SUPPORTED_PDF_EXTENSIONS:
        return JSONResponse({"error": f"Unsupported file type: {ext}"}, status_code=400)

    if ext in SUPPORTED_PDF_EXTENSIONS and not PDF_AVAILABLE:
        return JSONResponse({"error": "PDF support requires pypdf. Install it with: pip install pypdf"}, status_code=400)

    file_id = str(uuid.uuid4())
    safe_name = f"{file_id}_{Path(original_name).name}"
    save_path = UPLOADS_DIR / safe_name

    try:
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        text = extract_text_from_file(save_path, original_name)
        if not text.strip():
            return JSONResponse({"error": "Could not extract text from file or file is empty."}, status_code=400)

        chunks = chunk_text(text)
        if not chunks:
            return JSONResponse({"error": "No valid text chunks found in file."}, status_code=400)

        documents = load_documents()
        doc_chunks = load_doc_chunks()

        doc_meta = {
            "id": file_id,
            "filename": original_name,
            "stored_name": safe_name,
            "session_id": session_id,
            "content_type": file.content_type or mimetypes.guess_type(original_name)[0],
            "is_code": is_code_file(original_name),
            "uploaded_at": datetime.utcnow().isoformat(),
            "chunk_count": len(chunks)
        }
        documents.append(doc_meta)

        for idx, chunk in enumerate(chunks):
            emb = embed_text(chunk)
            doc_chunks.append({
                "id": str(uuid.uuid4()),
                "document_id": file_id,
                "session_id": session_id,
                "filename": original_name,
                "text": chunk,
                "embedding": emb,
                "chunk_index": idx,
                "is_code": is_code_file(original_name)
            })

        save_documents(documents)
        save_doc_chunks(doc_chunks)

        return {
            "message": "File uploaded and indexed successfully.",
            "file": doc_meta
        }

    except Exception as e:
        if save_path.exists():
            try:
                save_path.unlink()
            except Exception:
                pass
        return JSONResponse({"error": f"Upload failed: {str(e)}"}, status_code=500)


@app.delete("/files/{file_id}")
async def delete_file(file_id: str):
    documents = load_documents()
    doc_chunks = load_doc_chunks()

    target = next((d for d in documents if d.get("id") == file_id), None)
    if not target:
        return JSONResponse({"error": "File not found."}, status_code=404)

    stored_name = target.get("stored_name")
    if stored_name:
        path = UPLOADS_DIR / stored_name
        if path.exists():
            try:
                path.unlink()
            except Exception:
                pass

    documents = [d for d in documents if d.get("id") != file_id]
    doc_chunks = [c for c in doc_chunks if c.get("document_id") != file_id]

    save_documents(documents)
    save_doc_chunks(doc_chunks)

    return {"message": "File deleted successfully."}


@app.post("/memory/clear")
async def clear_memory(req: SessionRequest):
    clear_session_memory_only(req.session_id)
    return {"message": "Session memory cleared successfully."}


@app.post("/session/clear")
async def clear_session(req: SessionRequest):
    clear_session_everything(req.session_id)
    return {"message": "Session memory and uploaded files cleared successfully."}


@app.post("/chat")
async def chat(chat_request: ChatRequest):
    prompt = (chat_request.prompt or "").strip()
    session_id = (chat_request.session_id or "").strip()
    memory_mode = bool(chat_request.memory_mode)
    retrieval_mode = bool(chat_request.retrieval_mode)

    if not prompt:
        return JSONResponse({"error": "Prompt cannot be empty."}, status_code=400)

    ok, err = check_ollama()
    if not ok:
        def error_stream():
            yield json.dumps({"type": "error", "error": err}) + "\n"
        return StreamingResponse(error_stream(), media_type="application/x-ndjson")

    try:
        query_embedding = embed_text(prompt)

        doc_hits = retrieve_relevant_docs(session_id, query_embedding, TOP_K_DOCS) if retrieval_mode else []
        memory_hits = retrieve_relevant_memory(session_id, query_embedding, TOP_K_MEMORY) if memory_mode else []

        routing = detect_code_intent(prompt, doc_hits)
        use_code_model = routing["use_code_model"]
        model = CODE_MODEL if use_code_model else GENERAL_MODEL

        messages = build_messages(
            prompt=prompt,
            session_id=session_id,
            doc_hits=doc_hits,
            memory_hits=memory_hits,
            use_code_model=use_code_model,
            memory_mode=memory_mode,
            retrieval_mode=retrieval_mode
        )

        sources = build_sources_payload(doc_hits, memory_hits, retrieval_mode, memory_mode)

        payload = {
            "model": model,
            "messages": messages,
            "stream": True
        }

        def generate():
            full_response = ""

            yield json.dumps({
                "type": "meta",
                "model": model,
                "doc_context_count": len(doc_hits),
                "memory_context_count": len(memory_hits),
                "routing_score": routing["score"],
                "routing_reasons": routing["reasons"],
                "memory_mode": memory_mode,
                "retrieval_mode": retrieval_mode
            }) + "\n"

            try:
                with requests.post(CHAT_ENDPOINT, json=payload, stream=True, timeout=300) as r:
                    r.raise_for_status()

                    for raw_line in r.iter_lines(decode_unicode=True):
                        if not raw_line:
                            continue

                        try:
                            chunk = json.loads(raw_line)
                        except Exception:
                            yield json.dumps({"type": "warning", "message": "Skipped malformed model stream chunk."}) + "\n"
                            continue

                        if "error" in chunk:
                            yield json.dumps({"type": "error", "error": chunk["error"]}) + "\n"
                            return

                        if "message" in chunk:
                            content = chunk["message"].get("content", "")
                            if content:
                                full_response += content
                                yield json.dumps({"type": "chunk", "content": content}) + "\n"

                        if chunk.get("done") is True:
                            break

                if memory_mode:
                    add_memory_turn(session_id, "user", prompt)
                    if full_response.strip():
                        add_memory_turn(session_id, "assistant", full_response)

                yield json.dumps({"type": "sources", "sources": sources}) + "\n"
                yield json.dumps({"type": "done"}) + "\n"

            except Exception as e:
                yield json.dumps({"type": "error", "error": f"Chat failed: {str(e)}"}) + "\n"

        return StreamingResponse(generate(), media_type="application/x-ndjson")

    except Exception as e:
        def error_stream():
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"
        return StreamingResponse(error_stream(), media_type="application/x-ndjson")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)