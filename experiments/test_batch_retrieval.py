
import math

from src.retrieval.embedder import WisdomEmbedder
from src.retrieval.search import WisdomRetriever


def main():

    print("\n========== BATCH RETRIEVAL TEST ==========\n")

    # Load the embedding model once.
    embedder = WisdomEmbedder()

    # Load the FAISS retriever.
    retriever = WisdomRetriever(
        top_k=10,
        embedder=embedder
    )

    queries = [
        "How can I stop overthinking things I cannot control?",
        (
            "How can I stop overthinking things I cannot control? "
            "Situation: struggling with thoughts. "
            "Emotional state: anxiety. "
            "Wisdom themes: self-control, detachment. "
            "User goal: find clarity."
        )
    ]

    # Test individual retrieval.
    print("\nRunning individual retrieval...")

    individual_results = [
        retriever.search(query)
        for query in queries
    ]

    # Test batched retrieval.
    print("\nRunning batched retrieval...")

    batch_results = retriever.search_batch(queries)

    # Verify result counts.
    assert len(batch_results) == 2, (
        "Batch retrieval did not return two result lists."
    )

    # Compare individual and batched results.
    for i, query in enumerate(queries):

        individual = individual_results[i]
        batched = batch_results[i]

        assert len(individual) == len(batched), (
            f"Result count mismatch for query {i + 1}."
        )

        for j, (single, batch) in enumerate(
            zip(individual, batched)
        ):

            # Compare retrieved passage identity.
            assert (
                single.get("source_name"),
                single.get("page_start"),
                single.get("page_end"),
                single.get("text")
            ) == (
                batch.get("source_name"),
                batch.get("page_start"),
                batch.get("page_end"),
                batch.get("text")
            ), (
                f"Passage mismatch: query {i + 1}, "
                f"result {j + 1}"
            )

            # Compare similarity scores.
            single_score = single.get("similarity_score", 0)
            batch_score = batch.get("similarity_score", 0)

            assert math.isclose(
                single_score,
                batch_score,
                rel_tol=1e-4,
                abs_tol=1e-4
            ), (
                f"Score mismatch: query {i + 1}, "
                f"result {j + 1}"
            )

        print(
            f"PASS: Query {i + 1} individual and "
            "batch results match."
        )

    print("\nSUCCESS: Batch retrieval verification passed!")


if __name__ == "__main__":
    main()
