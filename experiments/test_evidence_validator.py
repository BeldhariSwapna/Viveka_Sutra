
from src.generation.evidence_validator import WisdomEvidenceValidator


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
        ),
    }


def make_principle():
    return {
        "principle": "Diligent effort can help a person progress.",
        "explanation": (
            "The passage emphasizes learning, good qualities, "
            "and diligent application."
        ),
        "application_boundary": (
            "The passage does not guarantee immediate success."
        ),
        "source": "Yoga Vasishta",
        "pages": "128 - 128",
        "passage_id": "P1",
        "evidence": (
            "by possession of good qualities, and by diligent "
            "application"
        ),
    }


def run_tests():
    validator = WisdomEvidenceValidator(use_semantic_check=False)
    passages = [make_passage()]

    # Test 1: Valid attribution and evidence.
    result = validator.validate(
        [make_principle()], passages
    )
    assert len(result["accepted"]) == 1
    assert len(result["rejected"]) == 0
    print("PASS: Valid principle accepted.")

    # Test 2: Fabricated evidence must be rejected.
    principle = make_principle()
    principle["evidence"] = (
        "Everyone succeeds immediately if they work hard."
    )

    result = validator.validate([principle], passages)
    assert len(result["accepted"]) == 0
    assert len(result["rejected"]) == 1
    print("PASS: Fabricated evidence rejected.")

    # Test 3: Incorrect source must be rejected.
    principle = make_principle()
    principle["source"] = "Ramayana"

    result = validator.validate([principle], passages)
    assert len(result["accepted"]) == 0
    print("PASS: Incorrect source rejected.")

    # Test 4: Incorrect page attribution must be rejected.
    principle = make_principle()
    principle["pages"] = "999"

    result = validator.validate([principle], passages)
    assert len(result["accepted"]) == 0
    print("PASS: Incorrect page attribution rejected.")

    # Test 5: A real quotation can still be paired with
    # an unsupported interpretation.
    principle = make_principle()
    principle["principle"] = (
        "This passage proves that comparing yourself "
        "with others is always harmful."
    )

    result = validator.validate([principle], passages)

    # This demonstrates the limitation of structural validation:
    # the quote matches, but semantic support is not evaluated.
    assert len(result["accepted"]) == 1
    print(
        "LIMITATION CONFIRMED: A genuine quote with an "
        "unsupported interpretation passes structural checks."
    )

    print("\nAll structural evidence validator tests passed.")


if __name__ == "__main__":
    run_tests()
