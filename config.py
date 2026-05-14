from dotenv import load_dotenv
import os

load_dotenv(override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
    print("\n[!] WARNING: GROQ_API_KEY is missing or set to placeholder.")
    print("[!] Please update the .env file with your actual Groq API Key.\n")

GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
SYSTEM_PROMPT = os.getenv("SYSTEM_PROMPT", "You are a helpful AI assistant.")