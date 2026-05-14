import sys
import logging
from fastapi import FastAPI
from pydantic import BaseModel
from groq import Groq

from cache import (
    get_history,
    save_history
)

from config import (
    GROQ_API_KEY,
    GROQ_MODEL,
    SYSTEM_PROMPT
)

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

import os
from dotenv import load_dotenv

def get_groq_client():
    global client
    if client is None:
        load_dotenv(override=True)
        key = os.getenv("GROQ_API_KEY")
        if key and key != "your_groq_api_key_here":
            client = Groq(api_key=key, timeout=20.0)
    return client

client = None




class ChatRequest(
    BaseModel
):

    session_id:str
    message:str


@app.get("/")
def home():
    return {"status": "Server is running!"}

@app.post("/chat")
def chat(request: ChatRequest):
    import time
    start_time = time.time()

    logger.info(f"Received request for session: {request.session_id}")
    history = get_history(request.session_id)
    logger.info(f"History retrieved. Length: {len(history)}")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": request.message})

    current_client = get_groq_client()
    if not current_client:
        return {"error": "Groq client is not initialized. Please check your API key in .env"}

    logger.info("Sending request to Groq...")
    try:
        completion = current_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.7
        )
        
        duration = round(time.time() - start_time, 2)
        logger.info(f"Response received from Groq in {duration}s.")
        print(f"Response time: {duration} seconds")

        ai_response = completion.choices[0].message.content

        # Update history
        history.append({"role": "user", "content": request.message})
        history.append({"role": "assistant", "content": ai_response})
        save_history(request.session_id, history)

        return {"response": ai_response}

    except Exception as e:
        logger.error(f"Error calling Groq API: {e}")
        return {"error": f"An error occurred: {str(e)}"}