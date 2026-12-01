
from src.retrieval.contextual_search import ContextualRetriever


def main():
    query = (
        "I'm confused to stay in this relationship "
        "or move on. It's so exhausting."
    )

    print("=" * 75)
    print("RETRIEVED PASSAGE INSPECTION")
    print("=" * 75)

    # Initialize the existing retrieval components.
    retriever = ContextualRetriever()

    # Use the same final contextual query from the earlier run.
    # This avoids calling Gemini again.
    contextual_query = (
        query
        + "\nSituation: The user is conflicted about whether "
        "to stay in their current relationship or end it, "
        "experiencing significant exhaustion."
        + "\nEmotional state: confused, exhausted"
        + "\nWisdom themes: relationships, discernment, "
        "letting go, emotional burnout"
        + "\nUser goal: To gain clarity on whether to stay "
        "in the relationship or move on."
    )

    # Retrieve with both queries.
    original_results = retriever.retriever.search(query)
    contextual_results = retriever.retriever.search(contextual_query)

    # Merge candidates and rerank using the original question.
    candidates = retriever.merge_results(
        original_results,
        contextual_results
    )

    results = retriever.reranker.rerank(
        query,
        candidates,
        top_k=5
    )

    print(f"\nOriginal-query results: {len(original_results)}")
    print(f"Contextual-query results: {len(contextual_results)}")
    print(f"Merged unique candidates: {len(candidates)}")
    print(f"Final passages: {len(results)}")

    for i, result in enumerate(results, start=1):
        print("\n" + "=" * 75)
        print(f"PASSAGE {i}")
        print("=" * 75)
        print(f"Source: {result.get('source_name')}")
        print(
            f"Pages: {result.get('page_start')}-"
            f"{result.get('page_end')}"
        )
        print(
            "Similarity: "
            f"{result.get('similarity_score', 0):.4f}"
        )
        print(
            "Reranker score: "
            f"{result.get('rerank_score', 0):.4f}"
        )
        print(f"Retrieved by: {result.get('retrieved_by', [])}")
        print("\nFULL PASSAGE TEXT:\n")
        print(result.get("text", "[No passage text found]"))


if __name__ == "__main__":
    main()
