from src.retrieval.contextual_search import ContextualRetriever


retriever = ContextualRetriever()

questions = [
    "I'm confused whether I should stay in this relationship or move on.",
    "How do I deal with failure after working very hard?",
    "What is the capital of Japan?",
    "What is the difference between Python and Java?"
]

for question in questions:

    print("\n" + "=" * 70)
    print("QUESTION:", question)

    result = retriever.search(question)

    print("Wisdom relevant:", result["wisdom_relevant"])
    print("Retrieved results:", len(result["reranked_results"]))

    if result["reranked_results"]:
        for item in result["reranked_results"][:3]:
            print(
                item["source_name"],
                "| Pages:",
                item["page_start"],
                "-",
                item["page_end"]
            )