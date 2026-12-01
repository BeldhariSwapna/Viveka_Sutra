
import json
import csv
from pathlib import Path

from experiments.evaluation_questions import EVALUATION_QUESTIONS

from src.retrieval.contextual_search import ContextualRetriever
from src.generation.wisdom_synthesizer import WisdomSynthesizer
from src.generation.mentor import WisdomMentor


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = PROJECT_ROOT / "experiments" / "evaluation_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULT_FILE = RESULTS_DIR / "evaluation_results.json"
CSV_FILE = RESULTS_DIR / "evaluation_metrics.csv"


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def get_validation_value(validation, *keys, default=None):
    """Read a validation value using possible field names."""

    if not isinstance(validation, dict):
        return default

    for key in keys:
        if key in validation:
            return validation[key]

    return default


def get_principle_metrics(principle):
    """Extract scores and validation status from a principle."""

    validation = principle.get("validation", {})

    support_score = get_validation_value(
        validation,
        "support_score",
        "support"
    )

    relevance_score = get_validation_value(
        validation,
        "relevance_score",
        "relevance"
    )

    unsupported_claims = get_validation_value(
        validation,
        "unsupported_claims",
        default=[]
    )

    if not isinstance(unsupported_claims, list):
        unsupported_claims = []

    accepted = get_validation_value(
        validation,
        "accepted",
        "passed"
    )

    if accepted is None:
        accepted = principle.get("accepted")

    rejection_reason = get_validation_value(
        validation,
        "rejection_reason",
        "reason",
        default=""
    )

    return {
        "support_score": support_score,
        "relevance_score": relevance_score,
        "unsupported_claims": unsupported_claims,
        "accepted": accepted,
        "rejection_reason": rejection_reason
    }


# ==========================================================
# MAIN EVALUATION
# ==========================================================

def run_evaluation():

    print("=" * 80)
    print("WISDOM AI MENTOR — EVALUATION")
    print("=" * 80)

    print(f"\nTotal questions: {len(EVALUATION_QUESTIONS)}")

    # ------------------------------------------------------
    # LOAD COMPONENTS
    # ------------------------------------------------------

    print("\nLoading retrieval system...")

    retriever = ContextualRetriever(
        retrieval_top_k=10,
        final_top_k=5
    )

    print("\nLoading wisdom synthesizer...")

    synthesizer = WisdomSynthesizer()

    print("\nLoading mentor...")

    mentor = WisdomMentor()

    # ------------------------------------------------------
    # RESULT COLLECTION
    # ------------------------------------------------------

    all_results = []
    principle_rows = []

    # ------------------------------------------------------
    # AGGREGATE METRICS
    # ------------------------------------------------------

    support_scores = []
    relevance_scores = []

    total_unsupported_claims = 0
    accepted_count = 0
    rejected_count = 0

    # ------------------------------------------------------
    # RUN EVALUATION QUESTIONS
    # ------------------------------------------------------

    for number, item in enumerate(
        EVALUATION_QUESTIONS,
        start=1
    ):

        question_id = item["id"]
        category = item["category"]
        question = item["question"]
        wisdom_expected = item["wisdom_expected"]

        print("\n" + "=" * 80)
        print(f"QUESTION {number}/{len(EVALUATION_QUESTIONS)}")
        print(f"ID: {question_id}")
        print(f"Category: {category}")
        print(f"Question: {question}")
        print("=" * 80)

        try:

            # ----------------------------------------------
            # STEP 1 — QUERY UNDERSTANDING + RETRIEVAL
            # ----------------------------------------------

            result = retriever.search(question)

            understanding = result["understanding"]
            retrieved = result["reranked_results"]

            # ----------------------------------------------
            # STEP 2 — WISDOM SYNTHESIS
            # ----------------------------------------------

            synthesis = synthesizer.synthesize(
                user_query=question,
                understanding=understanding,
                results=retrieved
            )

            wisdom_relevant = synthesis.get(
                "wisdom_relevant",
                False
            )

            principles = synthesis.get(
                "principles",
                []
            )

            rejected_principles = synthesis.get(
                "rejected_principles",
                []
            )

            # ----------------------------------------------
            # STEP 3 — FINAL MENTOR RESPONSE
            # ----------------------------------------------

            final_response = mentor.generate(
                user_query=question,
                understanding=understanding,
                wisdom_context=synthesis
            )

            # ----------------------------------------------
            # STEP 4 — WISDOM RELEVANCE METRIC
            # ----------------------------------------------

            wisdom_relevance_correct = (
                wisdom_relevant == wisdom_expected
            )

            # ----------------------------------------------
            # STEP 5 — PRINCIPLE METRICS
            # ----------------------------------------------

            question_support_scores = []
            question_relevance_scores = []

            question_unsupported_count = 0

            for principle_number, principle in enumerate(
                principles,
                start=1
            ):

                metrics = get_principle_metrics(principle)

                support = metrics["support_score"]
                relevance = metrics["relevance_score"]
                unsupported = metrics["unsupported_claims"]

                if isinstance(support, (int, float)):
                    support_scores.append(support)
                    question_support_scores.append(support)

                if isinstance(relevance, (int, float)):
                    relevance_scores.append(relevance)
                    question_relevance_scores.append(relevance)

                question_unsupported_count += len(unsupported)

                if metrics["accepted"] is True:
                    accepted_count += 1

                elif metrics["accepted"] is False:
                    rejected_count += 1

                principle_rows.append({

                    "question_id": question_id,
                    "category": category,
                    "principle_number": principle_number,

                    "principle": principle.get(
                        "principle",
                        ""
                    ),

                    "support_score": support,
                    "relevance_score": relevance,

                    "unsupported_claims_count": len(unsupported),

                    "unsupported_claims": json.dumps(
                        unsupported,
                        ensure_ascii=False
                    ),

                    "accepted": metrics["accepted"],

                    "rejection_reason": metrics[
                        "rejection_reason"
                    ]
                })

            # ----------------------------------------------
            # STEP 6 — STRUCTURALLY REJECTED PRINCIPLES
            # ----------------------------------------------

            for principle_number, principle in enumerate(
                rejected_principles,
                start=1
            ):

                principle_rows.append({

                    "question_id": question_id,
                    "category": category,
                    "principle_number": f"Rejected-{principle_number}",

                    "principle": principle.get(
                        "principle",
                        ""
                    ),

                    "support_score": "",
                    "relevance_score": "",

                    "unsupported_claims_count": "",

                    "unsupported_claims": "",

                    "accepted": False,

                    "rejection_reason": principle.get(
                        "rejection_reason",
                        principle.get("reason", "Rejected during validation")
                    )
                })

                rejected_count += 1

            total_unsupported_claims += question_unsupported_count

            # ----------------------------------------------
            # STEP 7 — SAVE QUESTION RESULT
            # ----------------------------------------------

            evaluation_result = {

                "id": question_id,
                "category": category,
                "question": question,

                "wisdom_expected": wisdom_expected,

                "query_understanding": understanding,

                "wisdom_relevant": wisdom_relevant,

                "wisdom_relevance_correct": (
                    wisdom_relevance_correct
                ),

                "retrieved_sources": [

                    {
                        "source": r.get("source_name"),
                        "page_start": r.get("page_start"),
                        "page_end": r.get("page_end"),
                        "similarity_score": r.get("similarity_score"),
                        "rerank_score": r.get("rerank_score")
                    }

                    for r in retrieved
                ],

                "wisdom_principles": principles,

                "rejected_principles": rejected_principles,

                "question_metrics": {

                    "average_support_score": (
                        sum(question_support_scores)
                        / len(question_support_scores)
                        if question_support_scores else None
                    ),

                    "average_relevance_score": (
                        sum(question_relevance_scores)
                        / len(question_relevance_scores)
                        if question_relevance_scores else None
                    ),

                    "unsupported_claims_count": (
                        question_unsupported_count
                    )
                },

                "final_response": final_response
            }

            all_results.append(evaluation_result)

            # ----------------------------------------------
            # STEP 8 — PRINT RESULTS
            # ----------------------------------------------

            print("\n--- QUERY UNDERSTANDING ---")

            print(
                "Type:",
                understanding.get("question_type")
            )

            print(
                "Themes:",
                understanding.get("possible_themes")
            )

            print(
                "Wisdom relevant:",
                wisdom_relevant
            )

            print(
                "Expected:",
                wisdom_expected
            )

            print(
                "Relevance correct:",
                wisdom_relevance_correct
            )

            print("\n--- PRINCIPLE METRICS ---")

            for principle in principles:

                metrics = get_principle_metrics(principle)

                print("\nPrinciple:", principle.get("principle"))

                print(
                    "Support score:",
                    metrics["support_score"]
                )

                print(
                    "Relevance score:",
                    metrics["relevance_score"]
                )

                print(
                    "Unsupported claims:",
                    len(metrics["unsupported_claims"])
                )

                print(
                    "Accepted:",
                    metrics["accepted"]
                )

            print("\n--- FINAL RESPONSE ---")
            print(final_response)

        except Exception as e:

            print("\nERROR:")
            print(str(e))

            all_results.append({

                "id": question_id,
                "category": category,
                "question": question,
                "wisdom_expected": wisdom_expected,
                "error": str(e)
            })

    # ======================================================
    # SAVE JSON RESULTS
    # ======================================================

    with RESULT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ======================================================
    # SAVE CSV METRICS
    # ======================================================

    csv_columns = [

        "question_id",
        "category",
        "principle_number",
        "principle",
        "support_score",
        "relevance_score",
        "unsupported_claims_count",
        "unsupported_claims",
        "accepted",
        "rejection_reason"
    ]

    with CSV_FILE.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_columns
        )

        writer.writeheader()
        writer.writerows(principle_rows)

    # ======================================================
    # FINAL AGGREGATE REPORT
    # ======================================================

    completed = [
        r for r in all_results
        if "error" not in r
    ]

    correct_relevance = sum(
        r.get("wisdom_relevance_correct", False)
        for r in completed
    )

    relevance_accuracy = (
        correct_relevance / len(completed) * 100
        if completed else 0
    )

    average_support = (
        sum(support_scores) / len(support_scores)
        if support_scores else 0
    )

    average_relevance = (
        sum(relevance_scores) / len(relevance_scores)
        if relevance_scores else 0
    )

    print("\n")
    print("=" * 80)
    print("FINAL EVALUATION REPORT")
    print("=" * 80)

    print(
        f"\nTotal questions: {len(EVALUATION_QUESTIONS)}"
    )

    print(
        f"Completed questions: {len(completed)}"
    )

    print(
        f"Failed questions: {len(all_results) - len(completed)}"
    )

    print("\n--- WISDOM RELEVANCE ---")

    print(
        f"Correct: {correct_relevance}/{len(completed)}"
    )

    print(
        f"Wisdom relevance accuracy: {relevance_accuracy:.2f}%"
    )

    print("\n--- EVIDENCE VALIDATION ---")

    print(
        f"Principles with support scores: {len(support_scores)}"
    )

    print(
        f"Average support score: {average_support:.3f}"
    )

    print(
        f"Principles with relevance scores: {len(relevance_scores)}"
    )

    print(
        f"Average relevance score: {average_relevance:.3f}"
    )

    print(
        f"Total unsupported claims: {total_unsupported_claims}"
    )

    print(
        f"Accepted principles: {accepted_count}"
    )

    print(
        f"Rejected principles: {rejected_count}"
    )

    print("\n--- THRESHOLD CHECK ---")

    print(
        "Support score >= 0.75:",
        average_support >= 0.75
        if support_scores else "NO SCORES"
    )

    print(
        "Relevance score >= 0.60:",
        average_relevance >= 0.60
        if relevance_scores else "NO SCORES"
    )

    print(
        "Unsupported claims = 0:",
        total_unsupported_claims == 0
    )

    print("\n--- OUTPUT FILES ---")

    print(f"JSON results: {RESULT_FILE}")
    print(f"CSV metrics: {CSV_FILE}")

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    run_evaluation()
