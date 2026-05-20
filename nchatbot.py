import requests
import json
import os
from config import GROQ_MODEL

def main():
    print("\n=== Groq Chatbot CLI ===")
    print("Type 'exit' to quit.\n")
    
    session_id = "cli_session"
    url = "http://127.0.0.1:8080/chat"
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        try:
            response = requests.post(
                url,
                json={
                    "session_id": session_id,
                    "message": user_input
                }
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"AI: {data.get('response')}")
            else:
                try:
                    err_detail = response.json().get('detail', response.text)
                    print(f"Error ({response.status_code}): {err_detail}")
                except:
                    print(f"Error ({response.status_code}): {response.text}")
        except Exception as e:
            print(f"Connection error: {e}")

if __name__ == "__main__":
    main()
