from src.retrieval.contextual_search import ContextualRetriever
from src.generation.wisdom_synthesizer import WisdomSynthesizer
from src.generation.mentor import WisdomMentor


def main():

    query = (
        "I'm confused to stay in this relationship "
        "or move on. It's so exhausting."
    )

    # -----------------------------------------
    # STEP 1: RETRIEVAL
    # -----------------------------------------

    print("=" * 70)
    print("STEP 1: RETRIEVAL")
    print("=" * 70)

    retriever = ContextualRetriever()
    result = retriever.search(query)

    print(
        f"Retrieved candidates: "
        f"{len(result['reranked_results'])}"
    )

    # -----------------------------------------
    # STEP 2: WISDOM SYNTHESIS
    # -----------------------------------------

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

    for i, principle in enumerate(
        synthesis.get("principles", []),
        start=1
    ):

        print(
            f"\nPrinciple {i}: "
            f"{principle.get('principle')}"
        )

        print(
            f"Source: "
            f"{principle.get('source')}"
        )

    # -----------------------------------------
    # STEP 3: MENTOR GENERATION
    # -----------------------------------------

    print("\n")
    print("=" * 70)
    print("STEP 3: FINAL MENTOR RESPONSE")
    print("=" * 70)

    mentor = WisdomMentor()

    response = mentor.generate(
        user_query=query,
        understanding=result["understanding"],
        wisdom_context=synthesis
    )

    print("\n")
    print(response)


if __name__ == "__main__":
    main()