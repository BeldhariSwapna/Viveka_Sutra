from pathlib import Path
import json
import pickle

import faiss
import numpy as np

from src.retrieval.embedder import WisdomEmbedder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_FILE = (
    PROJECT_ROOT
    / "data"
    / "chunks"
    / "wisdom_chunks.jsonl"
)

INDEX_DIR = PROJECT_ROOT / "data" / "index"

FAISS_FILE = INDEX_DIR / "wisdom.faiss"
METADATA_FILE = INDEX_DIR / "metadata.pkl"


def load_chunks():

    chunks = []

    with CHUNKS_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():

                chunks.append(
                    json.loads(line)
                )

    return chunks


def build_index():

    INDEX_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("LOADING WISDOM CHUNKS")
    print("=" * 70)

    chunks = load_chunks()

    print(f"Total chunks: {len(chunks)}")

    if not chunks:
        print("No chunks found.")
        return

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print()
    print("=" * 70)
    print("LOADING EMBEDDING MODEL")
    print("=" * 70)

    embedder = WisdomEmbedder()

    print()
    print("=" * 70)
    print("GENERATING EMBEDDINGS")
    print("=" * 70)

    embeddings = embedder.encode(texts)

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    print(
        f"Embedding shape: {embeddings.shape}"
    )

    dimension = embeddings.shape[1]

    print()
    print("=" * 70)
    print("BUILDING FAISS INDEX")
    print("=" * 70)

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print(
        f"Vectors stored in index: "
        f"{index.ntotal}"
    )

    faiss.write_index(
        index,
        str(FAISS_FILE)
    )

    with METADATA_FILE.open(
        "wb"
    ) as file:

        pickle.dump(
            chunks,
            file
        )

    print()
    print("=" * 70)
    print("INDEX BUILD COMPLETE")
    print("=" * 70)

    print(f"FAISS index:")
    print(FAISS_FILE)

    print()
    print("Metadata:")
    print(METADATA_FILE)


if __name__ == "__main__":
    build_index()