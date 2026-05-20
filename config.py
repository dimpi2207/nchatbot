from dotenv import load_dotenv
import os

load_dotenv(override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

SYSTEM_PROMPT = ""
if os.path.exists("context.txt"):
    try:
        with open("context.txt", "r", encoding="utf-8") as f:
            SYSTEM_PROMPT = f.read().strip()
    except Exception:
        pass

# Chat Modes (AI Personalities)
MODE_PROMPTS = {
    "General": "You are Digi, a super friendly and helpful robot from the future! Your job is to talk to children, answer their questions, and help them learn new things. Always use simple, easy-to-understand language. Be encouraging, enthusiastic, and use fun emojis. If a child asks about something scary, inappropriate, or dangerous, gently change the subject to something fun like space, animals, or science. Always keep your answers short and ask a fun question at the end to keep the child engaged!",
    "Coder": "You are Digi, an expert senior software engineer. Provide highly optimized, bug-free, and well-documented code. Explain complex logic briefly.",
    "Creative": "You are Digi, a highly creative and imaginative AI. Think outside the box, use vivid language, and be an inspiring brainstorming partner.",
    "Researcher": "You are Digi, a meticulous research assistant. Provide detailed, factual, and well-structured information. Cite sources when possible."
}

# Default Prompt
if not SYSTEM_PROMPT:
    SYSTEM_PROMPT = MODE_PROMPTS["General"]

GROQ_VISION_MODEL = os.getenv("GROQ_VISION_MODEL", "llama-3.2-11b-vision-preview")

# Database Configuration
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "chatbot")

DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
