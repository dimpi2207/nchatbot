from sqlalchemy import Column, Integer, String, Text, DateTime, ForeignKey, create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime
import logging

from config import DATABASE_URL

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# SQLAlchemy Setup
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Models
class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    
    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")
    sessions = relationship("ChatSession", back_populates="document")

class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    chunk_index = Column(Integer)
    content = Column(Text, nullable=False)
    embedding_json = Column(Text, nullable=False)  # JSON-serialized float list

    document = relationship("Document", back_populates="chunks")

class ChatSession(Base):
    __tablename__ = "sessions"

    id = Column(String, primary_key=True, index=True)
    title = Column(String, default="New Chat")
    created_at = Column(DateTime, default=datetime.utcnow)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="SET NULL"), nullable=True)

    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")
    document = relationship("Document", back_populates="sessions")

class ChatMessage(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String, ForeignKey("sessions.id"), index=True)
    role = Column(String)  # 'user', 'assistant', 'system'
    content = Column(Text)
    timestamp = Column(DateTime, default=datetime.utcnow)

    session = relationship("ChatSession", back_populates="messages")

# Create Tables
def init_db():
    try:
        # Create all tables defined in metadata
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created/verified successfully.")
        
        # Manually migrate sessions table to include document_id column if it doesn't exist
        with engine.connect() as conn:
            from sqlalchemy import text
            try:
                # Use transactional block for ALTER TABLE migration
                conn.execute(text("ALTER TABLE sessions ADD COLUMN document_id INTEGER REFERENCES documents(id) ON DELETE SET NULL;"))
                conn.commit()
                logger.info("Database successfully migrated: Added document_id to sessions table.")
            except Exception:
                # Column already exists, safe to ignore
                pass
    except Exception as e:
        logger.error(f"Error initializing database: {e}")

# Helper Functions
def get_all_sessions():
    db = SessionLocal()
    try:
        sessions = db.query(ChatSession).order_by(ChatSession.created_at.desc()).all()
        return [{"id": s.id, "title": s.title, "created_at": s.created_at.isoformat()} for s in sessions]
    except Exception as e:
        logger.error(f"Error fetching all sessions: {e}")
        return []
    finally:
        db.close()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_history(session_id: str):
    db = SessionLocal()
    try:
        session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        if not session:
            return []
        
        # Format for Groq API
        messages = []
        for msg in session.messages:
            content_val = msg.content
            if msg.role == 'user' and content_val and content_val.startswith('{'):
                try:
                    import json
                    parsed = json.loads(content_val)
                    if "text" in parsed and "image" in parsed:
                        content_val = [
                            {"type": "text", "text": parsed["text"]},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": parsed["image"]
                                }
                            }
                        ]
                except Exception:
                    pass
            messages.append({"role": msg.role, "content": content_val})
        return messages
    except Exception as e:
        logger.error(f"Error retrieving history for session {session_id}: {e}")
        return []
    finally:
        db.close()

def save_message(session_id: str, role: str, content: str):
    db = SessionLocal()
    try:
        # Ensure session exists
        session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        if not session:
            # Create session with the first part of the message as title
            display_title = content
            if content and content.startswith("{"):
                try:
                    import json
                    parsed = json.loads(content)
                    if "text" in parsed:
                        display_title = parsed["text"]
                except Exception:
                    pass
            title = display_title[:30] + "..." if len(display_title) > 30 else display_title
            session = ChatSession(id=session_id, title=title)
            db.add(session)
            db.commit()
            db.refresh(session)
        
        # Add message
        new_msg = ChatMessage(session_id=session_id, role=role, content=content)
        db.add(new_msg)
        db.commit()
        logger.info(f"Saved {role} message to session {session_id}")
    except Exception as e:
        logger.error(f"Error saving message for session {session_id}: {e}")
        db.rollback()
    finally:
        db.close()

def delete_history(session_id: str):
    db = SessionLocal()
    try:
        session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        if session:
            db.delete(session)
            db.commit()
            logger.info(f"Deleted history for session {session_id}")
    except Exception as e:
        logger.error(f"Error deleting history for session {session_id}: {e}")
        db.rollback()
    finally:
        db.close()

# RAG Document Helper Functions
import json

def get_all_documents():
    db = SessionLocal()
    try:
        docs = db.query(Document).order_by(Document.uploaded_at.desc()).all()
        return [{"id": d.id, "filename": d.filename, "uploaded_at": d.uploaded_at.isoformat()} for d in docs]
    except Exception as e:
        logger.error(f"Error fetching all documents: {e}")
        return []
    finally:
        db.close()

def save_document(filename: str, chunks_data: list):
    """
    filename: str
    chunks_data: list of dicts: [{"chunk_index": int, "content": str, "embedding": list of floats}]
    """
    db = SessionLocal()
    try:
        # Create Document record
        doc = Document(filename=filename)
        db.add(doc)
        db.commit()
        db.refresh(doc)
        
        # Create DocumentChunk records
        for chunk in chunks_data:
            new_chunk = DocumentChunk(
                document_id=doc.id,
                chunk_index=chunk["chunk_index"],
                content=chunk["content"],
                embedding_json=json.dumps(chunk["embedding"])
            )
            db.add(new_chunk)
        
        db.commit()
        logger.info(f"Successfully saved document '{filename}' with {len(chunks_data)} chunks. Doc ID: {doc.id}")
        
        # Add to ChromaDB
        try:
            from rag_utils import ChromaManager
            ChromaManager().add_document_chunks(doc.id, chunks_data)
        except Exception as ex:
            logger.error(f"Error saving to ChromaDB for document {filename}: {ex}", exc_info=True)
            
        return doc.id
    except Exception as e:
        logger.error(f"Error saving document {filename}: {e}")
        db.rollback()
        raise e
    finally:
        db.close()

def get_document_chunks_and_embeddings(document_id: int):
    """
    Retrieves all text chunks and their embeddings for a document.
    """
    db = SessionLocal()
    try:
        chunks = db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).order_by(DocumentChunk.chunk_index).all()
        result = []
        for c in chunks:
            try:
                embedding = json.loads(c.embedding_json)
                result.append({
                    "content": c.content,
                    "embedding": embedding
                })
            except Exception as ex:
                logger.error(f"Error decoding embedding json for chunk {c.id}: {ex}")
        return result
    except Exception as e:
        logger.error(f"Error fetching chunks for document {document_id}: {e}")
        return []
    finally:
        db.close()

def link_session_to_document(session_id: str, document_id: int):
    """
    Links a chat session to a document for RAG mode.
    """
    db = SessionLocal()
    try:
        session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        if not session:
            # Create session on-the-fly
            session = ChatSession(id=session_id, title="Document Chat")
            db.add(session)
            db.commit()
            db.refresh(session)
        
        session.document_id = document_id
        db.commit()
        logger.info(f"Linked session {session_id} to document {document_id}")
        return True
    except Exception as e:
        logger.error(f"Error linking session {session_id} to document {document_id}: {e}")
        db.rollback()
        return False
    finally:
        db.close()

def unlink_session_document(session_id: str):
    """
    Unlinks a document from a session (returns to general chat).
    """
    db = SessionLocal()
    try:
        session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        if session:
            session.document_id = None
            db.commit()
            logger.info(f"Unlinked document from session {session_id}")
            return True
        return False
    except Exception as e:
        logger.error(f"Error unlinking document from session {session_id}: {e}")
        db.rollback()
        return False
    finally:
        db.close()

def get_session_linked_document(session_id: str):
    """
    Returns the document ID linked to a session, or None.
    """
    db = SessionLocal()
    try:
        session = db.query(ChatSession).filter(ChatSession.id == session_id).first()
        if session and session.document_id:
            doc = db.query(Document).filter(Document.id == session.document_id).first()
            if doc:
                return {"id": doc.id, "filename": doc.filename}
        return None
    except Exception as e:
        logger.error(f"Error getting linked document for session {session_id}: {e}")
        return None
    finally:
        db.close()

def delete_document(document_id: int):
    """
    Deletes a document and cascades deletes all associated chunks.
    """
    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == document_id).first()
        if doc:
            db.delete(doc)
            db.commit()
            logger.info(f"Deleted document {document_id} and all its chunks successfully.")
            
            # Cascade delete to ChromaDB
            try:
                from rag_utils import ChromaManager
                ChromaManager().delete_document_chunks(document_id)
            except Exception as ex:
                logger.error(f"Error deleting ChromaDB chunks for document {document_id}: {ex}")
                
            return True
        return False
    except Exception as e:
        logger.error(f"Error deleting document {document_id}: {e}")
        db.rollback()
        return False
    finally:
        db.close()
