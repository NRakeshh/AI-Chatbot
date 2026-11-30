import firebase_admin
from firebase_admin import credentials, firestore
from langchain_google_firestore import FirestoreChatMessageHistory

from .config import COLLECTION_NAME_CHAT, SERVICE_ACCOUNT_KEY_PATH, SESSION_ID


def create_chat_history():
    if not firebase_admin._apps:
        cred = credentials.Certificate(SERVICE_ACCOUNT_KEY_PATH)
        firebase_admin.initialize_app(cred)

    client = firestore.client()
    return FirestoreChatMessageHistory(
        session_id=SESSION_ID,
        collection=COLLECTION_NAME_CHAT,
        client=client,
    )
