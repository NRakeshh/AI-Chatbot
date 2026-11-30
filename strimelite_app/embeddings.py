from typing import List

import cohere

from .config import COHERE_API_KEY


class EmbeddingGenerator:
    def __init__(self, api_key: str):
        self.client = cohere.Client(api_key)

    def generate(self, text: str) -> List[float]:
        response = self.client.embed(
            texts=[text],
            model="embed-english-v3.0",
            input_type="search_document",
        )
        return response.embeddings[0]


embedding_generator = EmbeddingGenerator(COHERE_API_KEY)
