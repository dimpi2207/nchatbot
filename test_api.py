import requests

def test_chat():
    url = "http://127.0.0.1:8000/chat"
    data = {
        "session_id": "test_user",
        "message": "Hello chatbot!"
    }
    try:
        response = requests.post(url, json=data)
        print(f"Status Code: {response.status_code}")
        print(f"Response Body: {response.json()}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    test_chat()
