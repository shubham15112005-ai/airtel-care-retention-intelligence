import numpy as np
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "outputs"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_retrieval_resources():

    articles = pd.read_csv(DATA / "kb_articles.csv")

    embedding_file = OUTPUT / "kb_embeddings.npz"

    saved = np.load(embedding_file)

    embeddings = saved[saved.files[0]]

    model = SentenceTransformer(MODEL_NAME)

    return articles, embeddings, model


def retrieve_articles(query, top_k=3):

    articles, embeddings, model = load_retrieval_resources()

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    similarities = cosine_similarity(
        query_embedding,
        embeddings
    )[0]

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "article_id": articles.iloc[index]["article_id"],
            "title": articles.iloc[index]["title"],
            "text": articles.iloc[index]["text"],
            "similarity": round(float(similarities[index]), 4)
        })

    return results


if __name__ == "__main__":

    print("\nSEMANTIC RETRIEVAL TEST\n")

    queries = [
        "I was charged twice. How can I get my money back?",
        "Can I carry forward unused internet data?",
        "My router stopped working. What should I do?",
        "How can I shift my broadband connection?"
    ]

    for query in queries:

        print("\nQUESTION:", query)
        print("-" * 65)

        results = retrieve_articles(query)

        for result in results:

            print(
                f"\n{result['article_id']} - {result['title']}"
            )

            print("Similarity:", result["similarity"])
            print("Answer:", result["text"])

    print("\nRETRIEVAL TEST COMPLETED")
