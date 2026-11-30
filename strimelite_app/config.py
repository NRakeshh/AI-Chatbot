import logging
import os

import pytesseract
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "https://a3eef839-d961-42dd-b259-15c5ac87c9bc.eu-west-1-0.aws.cloud.qdrant.io",
)
COLLECTION_NAME = "text-embeddings"
INDEX_NAME = "text-embeddings"

SESSION_ID = "user_session_new"
COLLECTION_NAME_CHAT = "chat_history"
SERVICE_ACCOUNT_KEY_PATH = os.getenv(
    "FIREBASE_CREDENTIALS_PATH", "firebase_credentials.json"
)
