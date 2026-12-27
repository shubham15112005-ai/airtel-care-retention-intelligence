import json
import numpy as np
import pandas as pd

from pathlib import Path
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(exist_ok=True)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

ARTICLES_FILE = DATA / "kb_articles.csv"

EMBEDDINGS_FILE = OUTPUTS / "kb_embeddings.npz"
METADATA_FILE = OUTPUTS / "kb_metadata.json"


# --------------------------------------------------
# LOAD KNOWLEDGE BASE
# --------------------------------------------------

def load_articles():

    if not ARTICLES_FILE.exists():
        raise FileNotFoundError(
            f"Knowledge base not found: {ARTICLES_FILE}"
        )

    df = pd.read_csv(ARTICLES_FILE)

    required_columns = [
        "article_id",
        "title",
        "text"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"Missing required column: {col}"
            )

    df = df.dropna(
        subset=required_columns
    ).copy()

    df["article_id"] = df["article_id"].astype(str)
    df["title"] = df["title"].astype(str)
    df["text"] = df["text"].astype(str)

    df["content"] = (
        "Title: " + df["title"] +
        "\nContent: " + df["text"]
    )

    return df


# --------------------------------------------------
# GENERATE EMBEDDINGS
# --------------------------------------------------

def generate_embeddings():

    print("\nPART F: EMBEDDING GENERATION")

    df = load_articles()

    print("Articles loaded:", len(df))

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Model loaded successfully.")

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        df["content"].tolist(),
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # Save embeddings
    np.savez_compressed(
        EMBEDDINGS_FILE,
        embeddings=embeddings
    )

    # Save article metadata
    metadata = []

    for _, row in df.iterrows():

        metadata.append({
            "article_id": row["article_id"],
            "title": row["title"],
            "text": row["text"]
        })

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEMBEDDING GENERATION COMPLETED")

    print("Total articles:", len(df))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimensions:", embeddings.shape[1])

    print("\nSaved files:")

    print(EMBEDDINGS_FILE)
    print(METADATA_FILE)

    return embeddings


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    generate_embeddings()