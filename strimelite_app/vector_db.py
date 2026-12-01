import logging
from typing import List

import qdrant_client
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import Neo4jVector
from langchain_core.documents import Document as DD
from pinecone import Pinecone
from qdrant_client.models import Distance, PointStruct, VectorParams

from .config import (
    COHERE_API_KEY,
    COLLECTION_NAME,
    INDEX_NAME,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USERNAME,
    PINECONE_API_KEY,
    QDRANT_API_KEY,
    QDRANT_URL,
)
from .embeddings import embedding_generator


class VectorDBManager:
    def __init__(self, db_choice: str):
        self.db_choice = db_choice
        self.pinecone_client = (
            Pinecone(api_key=PINECONE_API_KEY) if db_choice == "pinecone" else None
        )
        self.qdrant_client = (
            qdrant_client.QdrantClient(
                url=QDRANT_URL,
                api_key=QDRANT_API_KEY,
                timeout=60,
            )
            if db_choice == "qdrant"
            else None
        )
        self.neo4j_store = (
            Neo4jVector(
                url=NEO4J_URI,
                username=NEO4J_USERNAME,
                password=NEO4J_PASSWORD,
                embedding=CohereEmbeddings(
                    model="embed-english-v3.0",
                    cohere_api_key=COHERE_API_KEY,
                ),
                index_name="vector_index",
                node_label="Document",
                text_node_property="text",
                embedding_node_property="embedding",
            )
            if db_choice == "neo4j"
            else None
        )

    def _ensure_qdrant_collection(self, vector_size: int):
        if not self.qdrant_client.collection_exists(COLLECTION_NAME):
            self.qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=vector_size,
                    distance=Distance.COSINE,
                ),
            )
            logging.info("Created Qdrant collection %s.", COLLECTION_NAME)

    def upload(self, texts: List[str]):
        embeddings = [embedding_generator.generate(text) for text in texts]
        if self.db_choice == "pinecone":
            vectors = [
                {
                    "id": "documents",
                    "values": embeddings[i],
                    "metadata": {"text": texts[i]},
                }
                for i in range(len(texts))
            ]
            self.pinecone_client.Index(INDEX_NAME).upsert(vectors)
        elif self.db_choice == "qdrant":
            if embeddings:
                self._ensure_qdrant_collection(len(embeddings[0]))
            points = [
                PointStruct(
                    id=i,
                    vector=embeddings[i],
                    payload={"text": texts[i]},
                )
                for i in range(len(texts))
            ]
            self.qdrant_client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
            )
        elif self.db_choice == "neo4j":
            docs = [DD(page_content=text) for text in texts]
            self.neo4j_store.add_documents(docs)
        logging.info(f"Data uploaded to {self.db_choice} successfully!")

    def retrieve(self, query: str, top_k=3) -> str:
        query_embedding = embedding_generator.generate(query)
        if self.db_choice == "pinecone":
            results = self.pinecone_client.Index(INDEX_NAME).query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True,
            )
            retrieved_docs = [
                match["metadata"]["text"] for match in results.get("matches", [])
            ]
        elif self.db_choice == "qdrant":
            self._ensure_qdrant_collection(len(query_embedding))
            results = self.qdrant_client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_embedding,
                limit=top_k,
            )
            retrieved_docs = [point.payload["text"] for point in results.points]
        elif self.db_choice == "neo4j":
            docs = self.neo4j_store.similarity_search(query, k=top_k)
            retrieved_docs = [doc.page_content for doc in docs]
        else:
            return "No valid DB selected."
        return "\n".join(retrieved_docs)
