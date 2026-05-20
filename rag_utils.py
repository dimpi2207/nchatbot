import io
import os
import logging
from pydantic import BaseModel
import numpy as np

# Set up logging
logger = logging.getLogger(__name__)

def extract_pdf_text(file_bytes: bytes) -> str:
    """
    Extracts text from PDF bytes using pypdf.
    """
    from pypdf import PdfReader
    
    text = ""
    try:
        pdf_file = io.BytesIO(file_bytes)
        reader = PdfReader(pdf_file)
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        logger.info(f"Successfully extracted {len(text)} characters from {len(reader.pages)} PDF pages.")
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {e}")
        raise ValueError(f"Failed to process PDF file: {str(e)}")
        
    return text

def extract_txt_text(file_bytes: bytes) -> str:
    """
    Extracts text from plain text bytes.
    """
    try:
        text = file_bytes.decode("utf-8", errors="ignore")
        logger.info(f"Successfully read {len(text)} characters from TXT file.")
        return text
    except Exception as e:
        logger.error(f"Error reading TXT file: {e}")
        raise ValueError(f"Failed to process TXT file: {str(e)}")

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list:
    """
    Splits text into chunks of chunk_size with an overlap.
    Attempts to break chunks at natural sentence boundaries or whitespace.
    """
    chunks = []
    if not text or not text.strip():
        return chunks
        
    text = text.strip()
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        
        # If we are not at the end of the text, try to find a natural sentence/newline split point
        if end < len(text):
            # Look backwards for a newline or sentence end within the last 120 chars
            boundary = text.rfind("\n", start + chunk_size - 120, end)
            if boundary != -1 and boundary > start:
                end = boundary + 1
            else:
                boundary = text.rfind(". ", start + chunk_size - 100, end)
                if boundary != -1 and boundary > start:
                    end = boundary + 2
                else:
                    boundary = text.rfind(" ", start + chunk_size - 50, end)
                    if boundary != -1 and boundary > start:
                        end = boundary + 1
                        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        # Move start point back by the overlap amount
        next_start = end - overlap
        if next_start <= start:
            # Prevent infinite loop or negative index step back
            next_start = end
            
        start = next_start
        if start >= len(text) or (end == len(text)):
            break
            
    logger.info(f"Chunked text into {len(chunks)} chunks (size={chunk_size}, overlap={overlap}).")
    return chunks

class EmbeddingManager:
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(EmbeddingManager, cls).__new__(cls, *args, **kwargs)
            cls._instance.model = None
        return cls._instance
        
    def get_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            # Disable symlinks warning in Windows environment
            os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
            logger.info("Initializing SentenceTransformer model 'all-MiniLM-L6-v2' (locally)...")
            self.model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("SentenceTransformer model loaded successfully.")
        return self.model
        
    def get_embedding(self, text: str) -> list:
        """
        Generates a 384-dimension embedding vector for a given string.
        """
        model = self.get_model()
        embedding = model.encode(text, show_progress_bar=False)
        return embedding.tolist()
        
    def get_embeddings_batch(self, texts: list) -> list:
        """
        Generates embeddings in batch.
        """
        if not texts:
            return []
        model = self.get_model()
        embeddings = model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

def compute_cosine_similarity(query_vector: list, document_vectors: list) -> list:
    """
    Computes cosine similarities between a single query vector and a list of document vectors.
    """
    if not document_vectors:
        return []
        
    q_vec = np.array(query_vector)
    d_vecs = np.array(document_vectors)
    
    q_norm = np.linalg.norm(q_vec)
    if q_norm == 0:
        return [0.0] * len(document_vectors)
        
    d_norms = np.linalg.norm(d_vecs, axis=1)
    d_norms = np.where(d_norms == 0, 1e-9, d_norms)  # Avoid division by zero
    
    dots = np.dot(d_vecs, q_vec)
    similarities = dots / (q_norm * d_norms)
    
    return similarities.tolist()

class ChromaManager:
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(ChromaManager, cls).__new__(cls, *args, **kwargs)
            cls._instance.client = None
            cls._instance.collection = None
        return cls._instance
        
    def get_client(self):
        if self.client is None:
            import chromadb
            persist_dir = os.path.join(os.getcwd(), "chroma_db")
            logger.info(f"Initializing ChromaDB PersistentClient at: {persist_dir}")
            self.client = chromadb.PersistentClient(path=persist_dir)
        return self.client
        
    def get_collection(self):
        if self.collection is None:
            client = self.get_client()
            logger.info("Accessing or creating ChromaDB collection 'documents_collection'...")
            self.collection = client.get_or_create_collection(
                name="documents_collection",
                metadata={"hnsw:space": "cosine"}
            )
        return self.collection

    def add_document_chunks(self, document_id: int, chunks_data: list):
        """
        chunks_data: list of dicts: [{"chunk_index": int, "content": str, "embedding": list of floats}]
        """
        if not chunks_data:
            return
            
        collection = self.get_collection()
        
        ids = []
        embeddings = []
        documents = []
        metadatas = []
        
        for chunk in chunks_data:
            chunk_idx = chunk["chunk_index"]
            content = chunk["content"]
            embedding = chunk["embedding"]
            
            chunk_id = f"doc_{document_id}_chunk_{chunk_idx}"
            ids.append(chunk_id)
            embeddings.append(embedding)
            documents.append(content)
            metadatas.append({
                "document_id": int(document_id),
                "chunk_index": int(chunk_idx)
            })
            
        logger.info(f"Adding {len(ids)} document chunks to ChromaDB collection for Doc ID {document_id}...")
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        logger.info(f"Successfully added {len(ids)} chunks to ChromaDB.")

    def query_chroma(self, document_id: int, query_vector: list, top_k: int = 4) -> list:
        """
        Queries ChromaDB for the given document_id and query vector.
        Converts Cosine Distance to Cosine Similarity score.
        Returns a list of dicts: [{"content": str, "similarity": float}]
        """
        collection = self.get_collection()
        
        logger.info(f"Querying ChromaDB for document {document_id} (top_k={top_k})...")
        results = collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where={"document_id": int(document_id)}
        )
        
        selected_chunks = []
        if results and "documents" in results and results["documents"] and results["documents"][0]:
            docs = results["documents"][0]
            distances = results["distances"][0] if "distances" in results and results["distances"] else []
            
            for i in range(len(docs)):
                distance = distances[i] if i < len(distances) else 0.0
                similarity = 1.0 - distance
                
                selected_chunks.append({
                    "content": docs[i],
                    "similarity": float(similarity)
                })
                
        selected_chunks = sorted(selected_chunks, key=lambda x: x["similarity"], reverse=True)
        return selected_chunks

    def delete_document_chunks(self, document_id: int):
        """
        Deletes all chunks associated with a document_id.
        """
        collection = self.get_collection()
        logger.info(f"Deleting all vector chunks from ChromaDB for Doc ID {document_id}...")
        collection.delete(where={"document_id": int(document_id)})
        logger.info(f"Successfully deleted chunks for Doc ID {document_id} from ChromaDB.")
