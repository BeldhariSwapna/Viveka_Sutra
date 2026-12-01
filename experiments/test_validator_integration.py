
import json

from src.generation.evidence_validator import WisdomEvidenceValidator


class FakeInteraction:
    def __init__(self, response):
        self.output_text = json.dumps(response)


class FakeInteractions:
    def __init__(self, response):
        self.response = response
        self.call_count = 0

    def create(self, **kwargs):
        self.call_count += 1
        return FakeInteraction(self.response)


class FakeClient:
    def __init__(self, response):
        self.interactions = FakeInteractions(response)


def make_validator(response):
    validator = WisdomEvidenceValidator.__new__(
        WisdomEvidenceValidator
    )
    validator.use_semantic_check = True
    validator.model_name = "local-test"
    validator.client = FakeClient(response)
    return validator


def make_passage():
    return {
        "source_name": "Yoga Vasishta",
        "page_start": 128,
        "page_end": 128,
        "text": (
            "By learning the scriptures well from boyhood, "
            "by keeping company with the good, by possession "
            "of good qualities, and by diligent application, "
            "a man is sure to gain his object."
        )
    }


def make_principle():
    return {
        "principle": "Diligent application supports achievement.",
        "explanation": (
            "The passage emphasizes learning, good qualities "
            "and diligent application."
        ),
        "application_boundary": (
            "The passage does not guarantee immediate results."
        ),
        "source": "Yoga Vasishta",
        "pages": "128 - 128",
        "passage_id": "P1",
        "evidence": (
            "by possession of good qualities, and by diligent "
            "application"
        )
    }


def batch_response(support, relevance, claims=None):
    return {
        "evaluations": [
            {
                "id": 1,
                "support_score": support,
                "relevance_score": relevance,
                "unsupported_claims": claims or [],
                "reasoning": "Mock assessment."
            }
        ]
    }


def run_tests():
    passage = make_passage()
    principle = make_principle()
    query = "How can I improve through consistent effort?"

    # TEST 1: Strong support and relevance.
    validator = make_validator(
        batch_response(0.95, 0.90)
    )

    result = validator.validate(
        [principle], [passage], query
    )

    assert len(result["accepted"]) == 1
    assert len(result["rejected"]) == 0
    assert validator.client.interactions.call_count == 1

    print("PASS: Valid principle accepted.")

    # TEST 2: Weak passage support.
    validator = make_validator(
        batch_response(0.40, 0.90)
    )

    result = validator.validate(
        [principle], [passage], query
    )

    assert len(result["accepted"]) == 0
    assert len(result["rejected"]) == 1

    print("PASS: Weakly supported principle rejected.")

    # TEST 3: Weak question relevance.
    validator = make_validator(
        batch_response(0.90, 0.30)
    )

    result = validator.validate(
        [principle], [passage],
        "What is the capital of Japan?"
    )

    assert len(result["accepted"]) == 0
    assert len(result["rejected"]) == 1

    print("PASS: Irrelevant principle rejected.")

    # TEST 4: Unsupported claims.
    validator = make_validator(
        batch_response(
            0.95,
            0.90,
            ["The passage guarantees wealth."]
        )
    )

    result = validator.validate(
        [principle], [passage], query
    )

    assert len(result["accepted"]) == 0
    assert len(result["rejected"]) == 1

    print("PASS: Unsupported claims rejected.")

    # TEST 5: Semantic API failure.
    class FailingInteractions:
        def create(self, **kwargs):
            raise RuntimeError("Mock API failure")

    class FailingClient:
        interactions = FailingInteractions()

    validator = WisdomEvidenceValidator.__new__(
        WisdomEvidenceValidator
    )
    validator.use_semantic_check = True
    validator.model_name = "local-test"
    validator.client = FailingClient()

    result = validator.validate(
        [principle], [passage], query
    )

    assert len(result["accepted"]) == 0
    assert len(result["rejected"]) == 1
    assert "Batch semantic validation failed" in (
        result["rejected"][0]["reason"]
    )

    print("PASS: API failure does not approve principles.")

    # TEST 6: Multiple principles use only one API call.
    second_passage = {
        **passage,
        "source_name": "Yoga Vasishta"
    }

    second_principle = {
        **principle,
        "principle": "Learning and good company support growth.",
        "evidence": "by keeping company with the good"
    }

    response = {
        "evaluations": [
            {
                "id": 1,
                "support_score": 0.95,
                "relevance_score": 0.90,
                "unsupported_claims": [],
                "reasoning": "Strong support."
            },
            {
                "id": 2,
                "support_score": 0.88,
                "relevance_score": 0.85,
                "unsupported_claims": [],
                "reasoning": "Strong support."
            }
        ]
    }

    validator = make_validator(response)

    result = validator.validate(
        [principle, second_principle],
        [passage, second_passage],
        query
    )

    assert len(result["accepted"]) == 2
    assert len(result["rejected"]) == 0
    assert validator.client.interactions.call_count == 1

    print("PASS: Two principles validated using one API call.")

    print("\nAll validator integration tests passed.")


if __name__ == "__main__":
    run_tests()
