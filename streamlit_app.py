import streamlit as st
import json
import os
import uuid
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv(override=True)

# ==========================================
# Page Configuration
# ==========================================
st.set_page_config(
    page_title="Digi the Robot 🤖",
    page_icon="🤖",
    layout="centered"
)

# ==========================================
# Custom CSS for Child-Friendly Look
# ==========================================
st.markdown("""
<style>
    .stApp {
        background-color: #f0f8ff;
    }
    h1 {
        color: #ff6b6b;
        text-align: center;
        font-family: 'Comic Sans MS', 'Arial', sans-serif;
    }
    .stChatMessage {
        border-radius: 15px;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.title("Chat with Digi! 🌟")
st.write("### The friendliest robot from the future! 🚀")

# ==========================================
# Child-Friendly System Prompt
# ==========================================
SYSTEM_PROMPT = (
    "You are Digi, a super friendly and helpful robot from the future! "
    "Your job is to talk to children, answer their questions, and help them learn new things. "
    "Always use simple, easy-to-understand language. Be encouraging, enthusiastic, and use fun emojis. "
    "If a child asks about something scary, inappropriate, or dangerous, gently change the subject "
    "to something fun like space, animals, or science. "
    "Always keep your answers short and ask a fun question at the end to keep the child engaged!"
)

# ==========================================
# Groq Client (Cached so it only loads once)
# ==========================================
@st.cache_resource
def get_groq_client():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        st.error("GROQ_API_KEY is missing! Please add it to your .env file.")
        st.stop()
    return Groq(api_key=api_key)

client = get_groq_client()
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ==========================================
# Session State Initialization
# ==========================================
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# ==========================================
# Display Chat History
# ==========================================
for message in st.session_state.messages:
    avatar = "👧" if message["role"] == "user" else "🤖"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

# ==========================================
# Chat Input and Response
# ==========================================
if prompt := st.chat_input("Say hello to Digi! 👋"):
    # Display user message
    with st.chat_message("user", avatar="👧"):
        st.markdown(prompt)

    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Build messages list for Groq API
    api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in st.session_state.messages:
        api_messages.append({"role": msg["role"], "content": msg["content"]})

    # Call Groq API with streaming
    with st.chat_message("assistant", avatar="🤖"):
        message_placeholder = st.empty()
        full_response = ""

        try:
            stream = client.chat.completions.create(
                model=MODEL,
                messages=api_messages,
                temperature=0.7,
                stream=True
            )

            for chunk in stream:
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content
                    message_placeholder.markdown(full_response + "▌")

            # Final update without cursor
            message_placeholder.markdown(full_response)

        except Exception as e:
            full_response = f"Oops! Something went wrong: {str(e)}"
            message_placeholder.markdown(full_response)

    # Add assistant response to history
    st.session_state.messages.append({"role": "assistant", "content": full_response})
