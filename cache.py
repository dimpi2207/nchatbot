import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# This dictionary will store the chat history in the server's memory
# Note: This will be cleared every time the server restarts.
local_memory_cache = {}

def get_history(session_id):
    """Retrieves chat history from local memory."""
    try:
        return local_memory_cache.get(session_id, [])
    except Exception as e:
        logger.error(f"Local memory error (get): {e}")
        return []

def save_history(session_id, history):
    """Saves chat history to local memory."""
    try:
        # Keep only the last 20 messages to prevent memory from growing too large
        local_memory_cache[session_id] = history[-20:]
    except Exception as e:
        logger.error(f"Local memory error (save): {e}")

def delete_history(session_id):
    """Deletes chat history from local memory."""
    try:
        if session_id in local_memory_cache:
            del local_memory_cache[session_id]
    except Exception as e:
        logger.error(f"Local memory error (delete): {e}")