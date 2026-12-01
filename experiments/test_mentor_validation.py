
from src.generation.mentor import WisdomMentor


def main():
    mentor = WisdomMentor.__new__(WisdomMentor)

    # Test 1: Empty synthesis must not call Gemini.
    mentor.client = None

    response = mentor.generate(
        user_query="I'm confused about my relationship.",
        
        understanding={},
        wisdom_context={
            "wisdom_relevant": False,
            "principles": [],
        },
    )

    assert isinstance(response, str)
    assert len(response) > 0
    print("PASS: Empty synthesis handled without an API call.")

    # Test 2: Valid principles should reach prompt construction.
    principles = [
        {
            "principle": "A divided mind can contribute to distress.",
            "explanation": "The passage describes mental unrest.",
            "application_boundary": "It does not decide a relationship.",
            "source": "Yoga Vasishta",
            "pages": "109 - 109",
            "passage_id": "P1",
            "evidence": "My patience is almost worn out.",
        }
    ]

    prompt = mentor.build_prompt(
        user_query="I'm confused about my relationship.",
        understanding={},
        wisdom_context=principles,
    )

    assert "Yoga Vasishta" in prompt
    assert "A divided mind can contribute to distress." in prompt
    print("PASS: Valid principles included in mentor prompt.")

    # Test 3: Empty principle list must not call Gemini.
    response = mentor.generate(
        user_query="What should I do?",
        understanding={},
        wisdom_context={
            "wisdom_relevant": True,
            "principles": [],
        },
    )

    assert isinstance(response, str)
    assert len(response) > 0
    print("PASS: Empty principle list handled safely.")

    print("\nAll local mentor validation tests passed.")


if __name__ == "__main__":
    main()
