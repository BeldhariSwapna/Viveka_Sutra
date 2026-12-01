
from experiments.evaluation_questions import EVALUATION_QUESTIONS
from src.retrieval.embedder import WisdomEmbedder
from src.retrieval.search import WisdomRetriever
from src.retrieval.reranker import WisdomReranker
from src.retrieval.wisdom_gate import WisdomRelevanceGate


def main():
    print("=" * 80)
    print("WISDOM MENTOR - CONSOLIDATED LOCAL QUALITY CHECK")
    print("Gemini API calls: 0")
    print("=" * 80)

    embedder = WisdomEmbedder()
    retriever = WisdomRetriever(top_k=10, embedder=embedder)
    reranker = WisdomReranker()
    gate = WisdomRelevanceGate(
        threshold=0.55,
        margin=0.15,
        embedder=embedder
    )

    gate_pass = 0
    gate_fail = 0
    total_passages = 0
    output_file = "experiments/final_quality_results.txt"

    with open(output_file, "w", encoding="utf-8") as report:
        for item in EVALUATION_QUESTIONS:
            question_id = item["id"]
            question = item["question"]
            expected = item["wisdom_expected"]

            # Evaluate routing using the existing local gate.
            gate_result = gate.check(question)

            category = gate_result["category"]
            wisdom_relevant = gate_result["wisdom_relevant"]

            if wisdom_relevant == expected:
                gate_pass += 1
                gate_status = "PASS"
            else:
                gate_fail += 1
                gate_status = "CHECK"

            print(f"\n{'-' * 80}")
            print(f"{question_id} | {item['category']}")
            print(f"Question: {question}")
            print(f"Expected wisdom: {expected}")
            print(f"Gate category: {category}")
            print(
                f"Wisdom score: {gate_result['wisdom_score']:.4f} | "
                f"General score: {gate_result['general_score']:.4f}"
            )
            print(f"Gate result: {gate_status}")

            report.write(f"\n{'=' * 80}\n")
            report.write(f"{question_id} | {item['category']}\n")
            report.write(f"Question: {question}\n")
            report.write(f"Expected wisdom: {expected}\n")
            report.write(f"Gate result: {gate_result}\n")

            # Avoid retrieving wisdom passages for expected-general questions.
            if not expected:
                print("Retrieval: skipped (expected general question)")
                report.write("Retrieval: skipped (expected general question)\n")
                continue

            candidates = retriever.search(question)
            ranked = reranker.rerank(question, candidates, top_k=5)

            total_passages += len(ranked)

            if not ranked:
                print("WARNING: No passages retrieved.")
                report.write("WARNING: No passages retrieved.\n")
                continue

            print(f"Retrieved candidates: {len(candidates)}")
            print(f"Final passages: {len(ranked)}")

            for index, passage in enumerate(ranked, start=1):
                source = passage.get("source_name", "Unknown source")
                page_start = passage.get("page_start", "?")
                page_end = passage.get("page_end", "?")
                similarity = passage.get("similarity_score")
                rerank_score = passage.get("rerank_score")
                text = passage.get("text", "")

                print(f"\n  {index}. {source}, pages {page_start}-{page_end}")
                print(f"     Similarity: {similarity}")
                print(f"     Rerank score: {rerank_score}")
                print(f"     Passage: {text[:350].replace(chr(10), ' ')}")

                report.write(
                    f"\n{index}. {source}, pages {page_start}-{page_end}\n"
                )
                report.write(f"Similarity: {similarity}\n")
                report.write(f"Rerank score: {rerank_score}\n")
                report.write(f"Passage:\n{text}\n")

    total = len(EVALUATION_QUESTIONS)
    print(f"\n{'=' * 80}")
    print("FINAL SUMMARY")
    print(f"Questions evaluated: {total}")
    print(f"Gate matches: {gate_pass}/{total}")
    print(f"Gate mismatches to review: {gate_fail}")
    print(f"Passages returned for wisdom questions: {total_passages}")
    print(f"Detailed report: {output_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
