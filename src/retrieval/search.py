
from pathlib import Path
import pickle
import time

import faiss
import numpy as np

from src.retrieval.embedder import WisdomEmbedder


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_FILE = (
    PROJECT_ROOT
    / "data"
    / "index"
    / "wisdom.faiss"
)

METADATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "index"
    / "metadata.pkl"
)


class WisdomRetriever:

    def __init__(self, top_k=5, embedder=None):

        self.top_k = top_k

        print("Loading FAISS index...")
        self.index = faiss.read_index(str(INDEX_FILE))
        print(f"Vectors loaded: {self.index.ntotal}")

        print("Loading metadata...")
        with METADATA_FILE.open("rb") as file:
            self.metadata = pickle.load(file)

        print(f"Metadata records: {len(self.metadata)}")

        self.embedder = embedder or WisdomEmbedder()

    def search(self, query):

        return self.search_batch([query])[0]

    def search_batch(self, queries):

        if not queries:
            return []

        start = time.perf_counter()

        # STEP 1: Batch encode all queries.
        embeddings = self.embedder.encode(queries)

        embeddings = np.asarray(
            embeddings,
            dtype="float32"
        )

        # Ensure two-dimensional embeddings.
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        # STEP 2: One FAISS operation for all query vectors.
        scores, indices = self.index.search(
            embeddings,
            self.top_k
        )

        # STEP 3: Preserve separate results for each query.
        all_results = []

        for query_scores, query_indices in zip(
            scores,
            indices
        ):

            results = []

            for score, index in zip(
                query_scores,
                query_indices
            ):

                if index == -1:
                    continue

                chunk = self.metadata[int(index)].copy()

                chunk["similarity_score"] = float(score)

                results.append(chunk)

            all_results.append(results)

        print(
            f"[TIMING] Batch embedding and FAISS search: "
            f"{time.perf_counter() - start:.2f} seconds.",
            flush=True
        )

        return all_results


def main():

    retriever = WisdomRetriever(
        top_k=5
    )

    print()
    print("=" * 70)
    print("WISDOM RETRIEVAL")
    print("=" * 70)

    while True:

        query = input(
            "\nAsk anything "
            "(type 'exit' to quit): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = retriever.search(query)

        print()
        print("-" * 70)
        print("RETRIEVED WISDOM")
        print("-" * 70)

        for i, result in enumerate(
            results,
            start=1
        ):

            print()
            print(f"RESULT {i}")

            print(
                f"Source: "
                f"{result['source_name']}"
            )

            print(
                f"Pages: "
                f"{result['page_start']}"
                f"-"
                f"{result['page_end']}"
            )

            print(
                f"Similarity: "
                f"{result['similarity_score']:.4f}"
            )

            print(
                f"Text:\n"
                f"{result['text'][:1000]}"
            )

            print("-" * 70)


if __name__ == "__main__":
    main()
