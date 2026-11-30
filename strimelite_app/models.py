from langchain_openai import ChatOpenAI

from .config import GROQ_API_KEY


def create_model(choice):
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is missing from the environment.")

    return ChatOpenAI(
        model=choice,
        api_key=GROQ_API_KEY,
        base_url="https://api.groq.com/openai/v1",
    )
