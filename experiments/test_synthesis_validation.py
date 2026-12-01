
import json

from src.generation.wisdom_synthesizer import WisdomSynthesizer


class FakeInteraction:
    def __init__(self, output):
        self.output_text = json.dumps(output)


class FakeInteractions:
    def __init__(self, output):
        self.output = output

    def create(self, **kwargs):
        return FakeInteraction(self.output)


class FakeClient:
    def __init__(self, output):
        self.interactions = FakeInteractions(output)


class FakeValidator:

    @staticmethod
    def normalize(text):
        return " ".join(str(text).split()).casefold()

    def validate_structure(self, principles, passages):

        accepted = []
        rejected = []

        for principle in principles:

            passage_id = principle.get("passage_id", "")

            try:
                index = int(passage_id.replace("P", "")) - 1
                passage = passages[index]
            except (ValueError, IndexError, TypeError):
                rejected.append(principle)
                continue

            expected_source = passage.get("source_name", "")
            expected_pages = (
                f'{passage.get("page_start", "?")} - '
                f'{passage.get("page_end", "?")}'
            )

            evidence = self.normalize(
                principle.get("evidence", "")
            )

            passage_text = self.normalize(
                passage.get("text", "")
            )

            source_valid = (
                principle.get("source") == expected_source
            )

            pages_valid = (
                self.normalize(principle.get("pages", ""))
                == self.normalize(expected_pages)
            )

            evidence_valid = (
                bool(evidence) and evidence in passage_text
            )

            if source_valid and pages_valid and evidence_valid:
                accepted.append(principle)
            else:
                rejected.append(principle)

        return accepted, rejected

    def validate(self, principles, passages, user_query):
        return {
            "accepted": principles,
            "rejected": []
        }


def make_synthesizer(output):
    synthesizer = WisdomSynthesizer.__new__(
        WisdomSynthesizer
    )

    synthesizer.client = FakeClient(output)
    synthesizer.model_name = "local-test"
    synthesizer.validator = FakeValidator()

    return synthesizer


def make_passages():
    return [
        {
            "source_name": "Yoga Vasishta",
            "page_start": 109,
            "page_end": 109,
            "text": (
                "The mind is in a state of suspense. "
                "My patience is almost worn out."
            ),
        }
    ]


def make_valid_principle():
    return {
        "principle": "A divided mind can contribute to distress.",
        "explanation": "The passage describes mental unrest.",
        "application_boundary": "It does not decide a relationship.",
        "source": "Yoga Vasishta",
        "pages": "109 - 109",
        "passage_id": "P1",
        "evidence": "My patience is almost worn out.",
    }


def make_output(principles):
    return {
        "wisdom_relevant": True,
        "principles": principles,
        "mentor_response": (
            "Mental exhaustion can make decisions difficult. "
            "Take time to understand what is troubling you "
            "before deciding your next step."
        )
    }


def main():

    results = make_passages()

    # TEST 1: Valid source, page, evidence and mentor response.
    synthesizer = make_synthesizer(
        make_output([make_valid_principle()])
    )

    output = synthesizer.synthesize(
        user_query="I'm mentally exhausted.",
        understanding={},
        results=results
    )

    assert output["wisdom_relevant"] is True
    assert len(output["principles"]) == 1
    assert output["mentor_response"].strip()

    print(
        "PASS: Valid evidence and combined mentor response accepted."
    )

    # TEST 2: Fabricated source.
    invalid_principle = {
        **make_valid_principle(),
        "source": "A fabricated source"
    }

    synthesizer = make_synthesizer(
        make_output([invalid_principle])
    )

    output = synthesizer.synthesize(
        user_query="I'm mentally exhausted.",
        understanding={},
        results=results
    )

    assert output["wisdom_relevant"] is False
    assert output["principles"] == []
    assert len(output["rejected_principles"]) == 1
    assert output["mentor_response"] == ""

    print("PASS: Fabricated source rejected.")

    # TEST 3: Fabricated evidence.
    invalid_principle = {
        **make_valid_principle(),
        "evidence": "Everyone becomes successful immediately."
    }

    synthesizer = make_synthesizer(
        make_output([invalid_principle])
    )

    output = synthesizer.synthesize(
        user_query="I'm mentally exhausted.",
        understanding={},
        results=results
    )

    assert output["wisdom_relevant"] is False
    assert output["principles"] == []
    assert output["mentor_response"] == ""

    print("PASS: Fabricated evidence rejected.")

    # TEST 4: Incorrect page attribution.
    invalid_principle = {
        **make_valid_principle(),
        "pages": "999"
    }

    synthesizer = make_synthesizer(
        make_output([invalid_principle])
    )

    output = synthesizer.synthesize(
        user_query="I'm mentally exhausted.",
        understanding={},
        results=results
    )

    assert output["wisdom_relevant"] is False
    assert output["principles"] == []
    assert output["mentor_response"] == ""

    print("PASS: Incorrect page attribution rejected.")

    # TEST 5: Empty results must not call Gemini.
    synthesizer = make_synthesizer(
        make_output([])
    )

    synthesizer.client = None

    output = synthesizer.synthesize(
        user_query="A question",
        understanding={},
        results=[]
    )

    assert output == {
        "wisdom_relevant": False,
        "principles": [],
        "rejected_principles": [],
        "mentor_response": ""
    }

    print("PASS: Empty results handled without an API call.")

    print("\nAll local synthesis validation tests passed.")


if __name__ == "__main__":
    main()
