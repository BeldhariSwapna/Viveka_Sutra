from src.retrieval.contextual_search import ContextualRetriever
from src.generation.wisdom_synthesizer import WisdomSynthesizer


def main():

    query = (
        "I'm confused to stay in this relationship "
        "or move on. It's so exhausting."
    )

    print("=" * 70)
    print("STEP 1: RETRIEVAL")
    print("=" * 70)

    retriever = ContextualRetriever(
        retrieval_top_k=10,
        final_top_k=5
    )

    result = retriever.search(query)

    print("Retrieved:", len(
        result["reranked_results"]
    ))

    print("\n")

    print("=" * 70)
    print("STEP 2: WISDOM SYNTHESIS")
    print("=" * 70)

    synthesizer = WisdomSynthesizer()

    synthesis = synthesizer.synthesize(
        user_query=query,
        understanding=result["understanding"],
        results=result["reranked_results"]
    )

    print("\nWisdom Relevant:")
    print(
        synthesis.get(
            "wisdom_relevant"
        )
    )

    print("\nPrinciples:")

    for i, principle in enumerate(
        synthesis.get("principles", []),
        start=1
    ):

        print(f"\nPRINCIPLE {i}")

        print(
            "Principle:",
            principle.get("principle")
        )

        print(
            "Explanation:",
            principle.get("explanation")
        )

        print(
            "Source:",
            principle.get("source")
        )

        print(
            "Pages:",
            principle.get("pages")
        )


if __name__ == "__main__":
    main()