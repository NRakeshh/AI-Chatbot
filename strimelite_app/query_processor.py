from .vector_db import VectorDBManager


class AIQueryProcessor:
    def __init__(self, vector_db: VectorDBManager, llm, chat_history):
        self.vector_db = vector_db
        self.llm = llm
        self.chat_history = chat_history

    def generate_response(self, query: str) -> str:
        history_string = "\n".join(
            [
                f"User: {msg.content}" if msg.type == "human" else f"AI: {msg.content}"
                for msg in self.chat_history.messages
            ]
        )
        retrieved_docs = self.vector_db.retrieve(query)
        if not retrieved_docs.strip():
            retrieved_docs = "No relevant documents were retrieved."

        prompt = f"""
        You are a helpful conversational assistant. Answer the user's question directly.

        Use relevant retrieved documents as supporting context, especially for questions
        about uploaded files. If the documents do not answer the question, use your
        general knowledge instead of refusing. For questions specifically about the
        uploaded files, be clear when the answer is not present in the documents. Do
        not claim that information came from a document unless it appears in the
        retrieved text. If you are unsure, say so.

        Previous Conversation:
        {history_string}

        Query: {query}

        Retrieved Documents:
        {retrieved_docs}

        Answer:
        """
        response = self.llm.invoke(prompt)
        return response.content
