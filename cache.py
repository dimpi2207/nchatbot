# pyrefly: ignore [missing-import]
import redis
import json

from config import (
    REDIS_HOST,
    REDIS_PORT
)

redis_client=redis.Redis(
    host=REDIS_HOST,
    port=REDIS_PORT,
    decode_responses=True,
    socket_connect_timeout=1,
    socket_timeout=1
)



def get_history(session_id):
    try:
        data=redis_client.get(session_id)
        if data:
            return json.loads(data)
    except Exception as e:
        print(f"Redis error: {e}")
    return []


def save_history(session_id, messages):
    try:
        redis_client.set(
            session_id,
            json.dumps(messages),
            ex=86400
        )
    except Exception as e:
        print(f"Redis error: {e}")