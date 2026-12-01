
from src.generation.evidence_validator import WisdomEvidenceValidator


class FakeResponse:
    def __init__(self, output_text):
        self.output_text = output_text


class FakeInteractions:
    def __init__(self, output_text):
        self.output_text = output_text
        self.call_count = 0

    def create(self, model, input):
        self.call_count += 1
        return FakeResponse(self.output_text)


class FakeClient:
    def __init__(self, output_text):
        self.interactions = FakeInteractions(output_text)


def make_validator(response):
    validator = WisdomEvidenceValidator(use_semantic_check=False)
    validator.use_semantic_check = True
    validator.client = FakeClient(response)
    return validator


def run_tests():
    print("\nTesting batch semantic validation...\n")

    # Test 1: All principles receive strong assessments.
    response = """
    {
      "evaluations": [
        {
          "id": 1,
          "support_score": 0.95,
          "relevance_score": 0.90,
          "unsupported_claims": [],
          "reasoning": "The passage supports the principle."
        },
        {
          "id": 2,
          "support_score": 0.88,
          "relevance_score": 0.85,
          "unsupported_claims": [],
          "reasoning": "The passage supports the principle."
        }
      ]
    }
    """

    validator = make_validator(response)

    items = [
        {
            "principle": {
                "principle": "Self-control supports clarity."
            },
            "passage": {
                "source_name": "Vidur Niti",
                "text": "A sample passage."
            }
        },
        {
            "principle": {
                "principle": "Self-knowledge supports contentment."
            },
            "passage": {
                "source_name": "Ashtavakra Gita",
                "text": "Another sample passage."
            }
        }
    ]

    result = validator.check_semantic_support_batch(
        user_query="How can I develop inner peace?",
        items=items
    )

    assert len(result) == 2
    assert result[1]["support_score"] == 0.95
    assert result[2]["relevance_score"] == 0.85
    assert validator.client.interactions.call_count == 1

    print("PASS: Multiple principles assessed in one API call.")

    # Test 2: Weak support score is parsed.
    response = """
    {
      "evaluations": [
        {
          "id": 1,
          "support_score": 0.40,
          "relevance_score": 0.90,
          "unsupported_claims": [],
          "reasoning": "The passage provides weak support."
        }
      ]
    }
    """

    validator = make_validator(response)

    result = validator.check_semantic_support_batch(
        "Test question",
        items[:1]
    )

    assert result[1]["support_score"] == 0.40

    print("PASS: Weak support score correctly parsed.")

    # Test 3: Unsupported claims are parsed.
    response = """
    {
      "evaluations": [
        {
          "id": 1,
          "support_score": 0.90,
          "relevance_score": 0.90,
          "unsupported_claims": ["An unsupported interpretation."],
          "reasoning": "The explanation goes beyond the passage."
        }
      ]
    }
    """

    validator = make_validator(response)

    result = validator.check_semantic_support_batch(
        "Test question",
        items[:1]
    )

    assert len(result[1]["unsupported_claims"]) == 1

    print("PASS: Unsupported claims correctly parsed.")

    # Test 4: Invalid scores are rejected.
    response = """
    {
      "evaluations": [
        {
          "id": 1,
          "support_score": 1.5,
          "relevance_score": 0.90,
          "unsupported_claims": [],
          "reasoning": "Invalid score."
        }
      ]
    }
    """

    validator = make_validator(response)

    try:
        validator.check_semantic_support_batch(
            "Test question",
            items[:1]
        )
        raise AssertionError("Invalid score was not rejected.")
    except ValueError:
        print("PASS: Invalid semantic scores rejected.")

    # Test 5: Missing evaluation is rejected.
    response = """
    {
      "evaluations": []
    }
    """

    validator = make_validator(response)

    try:
        validator.check_semantic_support_batch(
            "Test question",
            items[:1]
        )
        raise AssertionError("Missing evaluation was not rejected.")
    except ValueError:
        print("PASS: Missing evaluations rejected.")

    print("\nAll batch semantic validation tests passed.")


if __name__ == "__main__":
    run_tests()
