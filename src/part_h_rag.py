import numpy as np
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CONFIDENCE_THRESHOLD = 0.30


class CustomerRAG:

    def __init__(self):

        print("Loading RAG resources...")

        self.articles = pd.read_csv(DATA / "kb_articles.csv")

        saved = np.load(OUTPUT / "kb_embeddings.npz")
        self.embeddings = saved[saved.files[0]]

        self.model = SentenceTransformer(MODEL_NAME)

        print("RAG system ready!")

    def retrieve(self, question, top_k=3):

        query_embedding = self.model.encode(
            [question],
            normalize_embeddings=True
        )

        scores = cosine_similarity(
            query_embedding,
            self.embeddings
        )[0]

        indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for idx in indices:

            results.append({
                "article_id": self.articles.iloc[idx]["article_id"],
                "title": self.articles.iloc[idx]["title"],
                "text": self.articles.iloc[idx]["text"],
                "score": float(scores[idx])
            })

        return results

    def generate_answer(self, question):

        results = self.retrieve(question)

        best = results[0]

        if best["score"] < CONFIDENCE_THRESHOLD:

            return {
                "answer": (
                    "I couldn't find sufficiently relevant "
                    "information in our knowledge base. "
                    "Please contact customer support."
                ),
                "source": "No reliable source found",
                "confidence": round(best["score"], 4)
            }

        return {
            "answer": best["text"],
            "source": f'{best["article_id"]} - {best["title"]}',
            "confidence": round(best["score"], 4)
        }

    def chat(self):

        print("\nAIRTEL CUSTOMER SUPPORT RAG")
        print("Type 'exit' to stop.\n")

        while True:

            question = input("Customer: ").strip()

            if question.lower() == "exit":
                print("Session ended.")
                break

            if not question:
                continue

            result = self.generate_answer(question)

            print("\nAssistant:", result["answer"])
            print("Source:", result["source"])
            print("Confidence:", result["confidence"])
            print("-" * 60)


if __name__ == "__main__":

    rag = CustomerRAG()

    test_questions = [
        "I was charged twice. How can I get my money back?",
        "Can I carry forward unused internet data?",
        "My router stopped working. What should I do?",
        "How can I shift my broadband connection?",
        "How do I activate international roaming?"
    ]

    print("\nRAG TESTING\n")

    for question in test_questions:

        result = rag.generate_answer(question)

        print("\nCustomer:", question)
        print("Assistant:", result["answer"])
        print("Source:", result["source"])
        print("Confidence:", result["confidence"])

    print("\nRAG TEST COMPLETED")

    rag.chat()
