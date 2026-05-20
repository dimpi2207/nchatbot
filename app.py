import os
import logging
import time
import json
from fastapi import FastAPI, HTTPException, status, Request, BackgroundTasks, UploadFile, File
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from pydantic import BaseModel
from groq import Groq, GroqError, RateLimitError, AuthenticationError, APIConnectionError
from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uuid
from database import (
    get_history,
    get_all_sessions,
    save_message,
    delete_history,
    init_db,
    get_all_documents,
    save_document,
    get_document_chunks_and_embeddings,
    link_session_to_document,
    unlink_session_document,
    get_session_linked_document,
    delete_document
)

from config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    SYSTEM_PROMPT
)

# Initialize FastAPI
app = FastAPI()

# Initialize Database
@app.on_event("startup")
def on_startup():
    init_db()

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("chatbot_errors.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Global Exception Handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal server error occurred. Please check logs."}
    )

# Specific Groq Error Handlers
@app.exception_handler(GroqError)
async def groq_exception_handler(request: Request, exc: GroqError):
    status_code = 502
    message = f"AI Provider Error: {str(exc)}"
    
    if isinstance(exc, RateLimitError):
        status_code = 429
        message = "Rate limit reached. Please wait a moment before sending more messages."
    elif isinstance(exc, AuthenticationError):
        status_code = 401
        message = "AI Authentication failed. Please check your API key."
    elif isinstance(exc, APIConnectionError):
        status_code = 503
        message = "Could not connect to AI provider. Please check your internet."

    logger.warning(f"Groq Error ({status_code}): {exc}")
    return JSONResponse(status_code=status_code, content={"detail": message})

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Groq Client management
client = None

def get_groq_client():
    global client
    if client is None:
        load_dotenv(override=True)
        key = os.getenv("GROQ_API_KEY")
        if not key or key == "your_groq_api_key_here":
            logger.error("Groq API Key is missing or invalid.")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Groq API key not configured correctly."
            )
        
        try:
            client = Groq(api_key=key, timeout=20.0)
            logger.info("Groq client initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to initialize Groq client: {str(e)}"
            )
    return client

# Data Models
from typing import Optional

class ChatRequest(BaseModel):
    session_id: str
    message: str
    image: Optional[str] = None  # Base64 data URL
    model: Optional[str] = None
    temperature: float = 0.7





# Mount the current directory as static to serve style.css
app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/config/model")
def get_config_model():
    from config import GROQ_MODEL
    return {"model": GROQ_MODEL}

@app.get("/")
def home():
    return FileResponse("index.html")

@app.get("/history/{session_id}")
def view_history(session_id: str):
    data = get_history(session_id)
    return {"session_id": session_id, "history": data}

@app.get("/sessions")
def list_sessions():
    sessions = get_all_sessions()
    return {"sessions": sessions}

@app.delete("/history/{session_id}")
def clear_history(session_id: str):
    delete_history(session_id)
    return {"message": "History deleted"}

from fastapi.responses import StreamingResponse

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    logger.info(f"Received streaming request for session: {request.session_id}")
    
    if not request.message.strip() and not request.image:
        raise HTTPException(status_code=400, detail="Message or image cannot be empty")

    history = get_history(request.session_id)
    
    # Check if this session is currently linked to a RAG document
    doc_info = get_session_linked_document(request.session_id)
    is_rag_mode = False
    selected_chunks = []
    
    if doc_info and not request.image:  # Only perform RAG for pure text queries
        doc_id = doc_info["id"]
        logger.info(f"Performing RAG for session {request.session_id} on document {doc_id} ('{doc_info['filename']}')")
        
        try:
            # Generate query embedding
            from rag_utils import EmbeddingManager, ChromaManager
            embedder = EmbeddingManager()
            query_vector = embedder.get_embedding(request.message)
            
            # Query ChromaDB for top matched chunks
            chroma_results = ChromaManager().query_chroma(doc_id, query_vector, top_k=4)
            if chroma_results:
                threshold = 0.30
                max_similarity = chroma_results[0]["similarity"] if chroma_results else 0.0
                logger.info(f"Max similarity score via ChromaDB: {max_similarity:.4f}")
                
                if max_similarity < threshold:
                    # Return exact fallback as strictly requested in the assignment
                    def generate_fallback():
                        yield "The requested information is not available in the uploaded document."
                        save_message(request.session_id, "user", request.message)
                        save_message(request.session_id, "assistant", "The requested information is not available in the uploaded document.")
                    return StreamingResponse(generate_fallback(), media_type="text/plain")
                
                is_rag_mode = True
                for chunk in chroma_results:
                    if chunk["similarity"] >= threshold:
                        selected_chunks.append(chunk)
        except Exception as e:
            logger.error(f"RAG processing failed: {e}", exc_info=True)

    # Check if this request or history has any images
    has_image = bool(request.image)
    if not has_image:
        for msg in history:
            if isinstance(msg.get("content"), list):
                has_image = True
                break

    from config import GROQ_VISION_MODEL
    active_model = GROQ_VISION_MODEL if has_image else (request.model if request.model else GROQ_MODEL)
    logger.info(f"Using model {active_model} (has_image={has_image}, RAG={is_rag_mode})")

    # Format the current user message
    if request.image:
        current_content = [
            {"type": "text", "text": request.message},
            {
                "type": "image_url",
                "image_url": {
                    "url": request.image
                }
            }
        ]
    elif is_rag_mode and selected_chunks:
        # Build strict RAG prompt limiting AI response strictly to document segment text
        context_str = "\n\n".join([f"[Source Segment #{i+1} (Match: {c['similarity']:.2f})]:\n{c['content']}" for i, c in enumerate(selected_chunks)])
        current_content = (
            "You are Digi, an advanced Retrieval-Augmented Assistant. You must answer the user's question based strictly and ONLY on the provided context segments.\n"
            "Guidelines:\n"
            "- Rely solely on the provided segments to answer. Do not use outside facts or generalize.\n"
            "- If the segment text does not contain the answer, you must state exactly: 'The requested information is not available in the uploaded document.'\n"
            "- Answer in a natural, direct, and concise manner.\n\n"
            f"Retrieved Document Segments:\n{context_str}\n\n"
            f"User Question: {request.message}"
        )
    else:
        current_content = request.message

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    # Append history cleanly, stripping prompt boilerplate from previous RAG cycles to save token limits
    for msg in history:
        content_val = msg["content"]
        if isinstance(content_val, str) and "Retrieved Document Segments:" in content_val:
            parts = content_val.split("User Question: ")
            if len(parts) > 1:
                content_val = parts[1].strip()
        messages.append({"role": msg["role"], "content": content_val})
        
    messages.append({"role": "user", "content": current_content})

    current_client = get_groq_client()

    def generate():
        full_response = ""
        try:
            stream = current_client.chat.completions.create(
                model=active_model,
                messages=messages,
                temperature=0.3 if is_rag_mode else 0.7, # Lower temperature for strict factual RAG
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content
                    yield content

            # Yield citations JSON at the end of the stream for RAG sessions
            if is_rag_mode and selected_chunks:
                citations_list = [{"content": c["content"], "similarity": c["similarity"]} for c in selected_chunks]
                yield f"\n\n---CITATIONS---\n{json.dumps(citations_list)}"

            # Save clean history after stream finishes successfully (without raw context and helper suffix)
            if request.image:
                db_content = json.dumps({"text": request.message, "image": request.image})
            else:
                db_content = request.message
            
            save_message(request.session_id, "user", db_content)
            save_message(request.session_id, "assistant", full_response)

        except Exception as e:
            logger.error(f"Error during stream generation: {e}")
            yield f"ERROR: {str(e)}"

    return StreamingResponse(generate(), media_type="text/plain")

@app.post("/chat")
def chat(request: ChatRequest):
    logger.info(f"Received request for session: {request.session_id}")
    
    if not request.message.strip() and not request.image:
        raise HTTPException(status_code=400, detail="Message or image cannot be empty")
    
    history = get_history(request.session_id)
    doc_info = get_session_linked_document(request.session_id)
    is_rag_mode = False
    selected_chunks = []
    
    if doc_info and not request.image:
        doc_id = doc_info["id"]
        try:
            from rag_utils import EmbeddingManager, ChromaManager
            embedder = EmbeddingManager()
            query_vector = embedder.get_embedding(request.message)
            
            # Query ChromaDB for top matched chunks
            chroma_results = ChromaManager().query_chroma(doc_id, query_vector, top_k=4)
            if chroma_results:
                threshold = 0.30
                max_similarity = chroma_results[0]["similarity"] if chroma_results else 0.0
                logger.info(f"Max similarity score via ChromaDB: {max_similarity:.4f}")
                
                if max_similarity < threshold:
                    ai_response = "The requested information is not available in the uploaded document."
                    save_message(request.session_id, "user", request.message)
                    save_message(request.session_id, "assistant", ai_response)
                    return {"response": ai_response}
                
                is_rag_mode = True
                for chunk in chroma_results:
                    if chunk["similarity"] >= threshold:
                        selected_chunks.append(chunk)
        except Exception as e:
            logger.error(f"RAG non-streaming failed: {e}", exc_info=True)

    has_image = bool(request.image)
    if not has_image:
        for msg in history:
            if isinstance(msg.get("content"), list):
                has_image = True
                break

    from config import GROQ_VISION_MODEL
    active_model = GROQ_VISION_MODEL if has_image else (request.model if request.model else GROQ_MODEL)

    if request.image:
        current_content = [
            {"type": "text", "text": request.message},
            {
                "type": "image_url",
                "image_url": {
                    "url": request.image
                }
            }
        ]
    elif is_rag_mode and selected_chunks:
        context_str = "\n\n".join([f"[Source Segment #{i+1} (Match: {c['similarity']:.2f})]:\n{c['content']}" for i, c in enumerate(selected_chunks)])
        current_content = (
            "You are Digi, an advanced Retrieval-Augmented Assistant. You must answer the user's question based strictly and ONLY on the provided context segments.\n"
            "Guidelines:\n"
            "- Rely solely on the provided segments to answer. Do not use outside facts or generalize.\n"
            "- If the segment text does not contain the answer, you must state exactly: 'The requested information is not available in the uploaded document.'\n"
            "- Answer in a natural, direct, and concise manner.\n\n"
            f"Retrieved Document Segments:\n{context_str}\n\n"
            f"User Question: {request.message}"
        )
    else:
        current_content = request.message

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in history:
        content_val = msg["content"]
        if isinstance(content_val, str) and "Retrieved Document Segments:" in content_val:
            parts = content_val.split("User Question: ")
            if len(parts) > 1:
                content_val = parts[1].strip()
        messages.append({"role": msg["role"], "content": content_val})
        
    messages.append({"role": "user", "content": current_content})

    current_client = get_groq_client()

    try:
        completion = current_client.chat.completions.create(
            model=active_model,
            messages=messages,
            temperature=0.3 if is_rag_mode else request.temperature
        )
        
        ai_response = completion.choices[0].message.content
        
        save_message(request.session_id, "user", request.message)
        save_message(request.session_id, "assistant", ai_response)

        return {"response": ai_response}

    except Exception as e:
        logger.error(f"Error calling Groq API: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Groq API Error: {str(e)}"
        )

# ==========================================
# Models API Endpoint
# ==========================================

@app.get("/api/models")
def get_all_models():
    try:
        current_client = get_groq_client()
        models_data = current_client.models.list().data
        # Filter out audio models like whisper and prompt guards
        chat_models = [m.id for m in models_data if "whisper" not in m.id.lower() and "guard" not in m.id.lower()]
        chat_models.sort()
        return {"models": chat_models}
    except Exception as e:
        logger.error(f"Error fetching models: {e}")
        return {"models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]}

# ==========================================
# RAG Document API Endpoints
# ==========================================

# Dictionary to track background indexing progress
upload_statuses = {}

def process_document_task(task_id: str, filename: str, file_bytes: bytes):
    try:
        upload_statuses[task_id] = {"status": "processing", "progress": 20, "detail": "Extracting textual content..."}
        
        # 1. Text Extraction
        from rag_utils import extract_pdf_text, extract_txt_text
        if filename.lower().endswith(".pdf"):
            text = extract_pdf_text(file_bytes)
        elif filename.lower().endswith(".txt"):
            text = extract_txt_text(file_bytes)
        else:
            raise ValueError("Unsupported file format. Only PDF and TXT are supported.")
            
        if not text.strip():
            raise ValueError("No readable text could be extracted from this document.")
            
        upload_statuses[task_id] = {"status": "processing", "progress": 50, "detail": "Splitting document into text chunks..."}
        
        # 2. Chunking
        from rag_utils import chunk_text, EmbeddingManager
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("Document was empty or did not yield any text segments.")
            
        upload_statuses[task_id] = {"status": "processing", "progress": 70, "detail": f"Generating vector embeddings for {len(chunks)} chunks..."}
        
        # 3. Embedding Generation
        embedder = EmbeddingManager()
        embeddings = embedder.get_embeddings_batch(chunks)
        
        chunks_data = []
        for idx, (chunk_text_val, embedding_vec) in enumerate(zip(chunks, embeddings)):
            chunks_data.append({
                "chunk_index": idx,
                "content": chunk_text_val,
                "embedding": embedding_vec
            })
            
        upload_statuses[task_id] = {"status": "processing", "progress": 90, "detail": "Indexing chunks in database..."}
        
        # 4. Save to Database
        doc_id = save_document(filename, chunks_data)
        
        upload_statuses[task_id] = {
            "status": "completed",
            "progress": 100,
            "document_id": doc_id,
            "detail": f"Document '{filename}' uploaded and indexed successfully!"
        }
        logger.info(f"RAG indexing completed successfully for document: {filename} (Doc ID: {doc_id})")
        
    except Exception as e:
        logger.error(f"Error processing RAG document '{filename}': {e}", exc_info=True)
        upload_statuses[task_id] = {
            "status": "failed",
            "progress": 0,
            "error": str(e)
        }

@app.post("/document/upload")
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    filename = file.filename
    if not filename.lower().endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only PDF and TXT documents are supported.")
        
    try:
        file_bytes = await file.read()
        task_id = str(uuid.uuid4())
        
        # Initialize status
        upload_statuses[task_id] = {
            "status": "queued",
            "progress": 5,
            "detail": "Starting background worker..."
        }
        
        # Add background processing task
        background_tasks.add_task(process_document_task, task_id, filename, file_bytes)
        
        return {"task_id": task_id}
    except Exception as e:
        logger.error(f"Failed to receive uploaded file: {e}")
        raise HTTPException(status_code=500, detail=f"File upload failed: {str(e)}")

@app.get("/document/upload/status/{task_id}")
def get_upload_status(task_id: str):
    if task_id not in upload_statuses:
        raise HTTPException(status_code=404, detail="Task not found")
    return upload_statuses[task_id]

@app.get("/documents")
def list_documents():
    docs = get_all_documents()
    return {"documents": docs}

@app.post("/session/{session_id}/link/{document_id}")
def link_session(session_id: str, document_id: int):
    success = link_session_to_document(session_id, document_id)
    if success:
        return {"message": "Session linked to document"}
    raise HTTPException(status_code=500, detail="Failed to link session")

@app.post("/session/{session_id}/unlink")
def unlink_session(session_id: str):
    success = unlink_session_document(session_id)
    if success:
        return {"message": "Session unlinked"}
    raise HTTPException(status_code=500, detail="Failed to unlink session")

@app.get("/session/{session_id}/linked")
def get_linked_document(session_id: str):
    doc_info = get_session_linked_document(session_id)
    return {"linked_document": doc_info}

@app.delete("/document/{document_id}")
def remove_document(document_id: int):
    success = delete_document(document_id)
    if success:
        return {"message": "Document deleted"}
    raise HTTPException(status_code=404, detail="Document not found")
