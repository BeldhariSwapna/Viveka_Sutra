
from src.retrieval.contextual_search import ContextualRetriever


print("\n" + "=" * 70)
print("GEMINI-FREE ROUTING TEST")
print("=" * 70)

retriever = ContextualRetriever()


# Track calls to the fake analyzer
analyzer_calls = []


def fake_analyze_wisdom(query, conversation_history=None):
    analyzer_calls.append(query)

    return {
        "question_type": "reflective_guidance",
        "situation": "A personal life decision",
        "emotional_state": "uncertain",
        "possible_themes": ["decision_making"],
        "user_goal": "clarity",
        "wisdom_relevant": True,
        "response_mode": "wisdom_guidance"
    }


def fake_analyze_general(query, conversation_history=None):
    analyzer_calls.append(query)

    return {
        "question_type": "general_information",
        "situation": "",
        "emotional_state": "",
        "possible_themes": [],
        "user_goal": "get factual information",
        "wisdom_relevant": False,
        "response_mode": "general_answer"
    }


# ---------------------------------------------------------
# TEST 1: General question must bypass the analyzer
# ---------------------------------------------------------

print("\nTEST 1: General question")

retriever.analyzer.analyze = fake_analyze_wisdom

result = retriever.search("What is Python?")

assert result["gate_category"] == "general"
assert result["wisdom_relevant"] is False
assert len(result["reranked_results"]) == 0
assert len(analyzer_calls) == 0

print("PASS: General question bypassed the analyzer.")


# ---------------------------------------------------------
# TEST 2: Ambiguous question, Gemini says wisdom is relevant
# ---------------------------------------------------------

print("\nTEST 2: Ambiguous question -> wisdom relevant")

retriever.analyzer.analyze = fake_analyze_wisdom

result = retriever.search(
    "I don't know which career path I should choose."
)

assert result["gate_category"] == "ambiguous"
assert result["wisdom_relevant"] is True
assert len(analyzer_calls) == 1
assert len(result["reranked_results"]) > 0

print("PASS: Ambiguous question continued to retrieval.")


# ---------------------------------------------------------
# TEST 3: Ambiguous question, Gemini says wisdom is irrelevant
# ---------------------------------------------------------

print("\nTEST 3: Ambiguous question -> wisdom NOT relevant")

retriever.analyzer.analyze = fake_analyze_general

result = retriever.search(
    "I don't know which career path I should choose."
)

assert result["gate_category"] == "ambiguous"
assert result["wisdom_relevant"] is False
assert len(result["initial_results"]) == 0
assert len(result["reranked_results"]) == 0

print("PASS: Wisdom retrieval was stopped after the decision.")


# ---------------------------------------------------------
# TEST 4: Clearly wisdom-related question
# ---------------------------------------------------------

print("\nTEST 4: Clearly wisdom-related question")

retriever.analyzer.analyze = fake_analyze_wisdom

result = retriever.search(
    "I'm confused whether I should stay in this relationship or move on."
)

assert result["gate_category"] == "wisdom"
assert result["wisdom_relevant"] is True
assert len(result["reranked_results"]) > 0

print("PASS: Wisdom question reached retrieval and reranking.")


# ---------------------------------------------------------
# FINAL
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("ALL FOUR ROUTING TESTS PASSED")
print("=" * 70)
