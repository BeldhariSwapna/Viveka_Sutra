
from src.safety.safety_detector import SafetyDetector
from src.safety.risk_classifier import RiskClassifier
from src.safety.crisis_responder import CrisisResponder


def main():

    detector = SafetyDetector()
    classifier = RiskClassifier()
    responder = CrisisResponder()

    test_cases = [

        {
            "name": "Normal question",
            "message": "How can I improve my concentration?",
            "expected": "low"
        },

        {
            "name": "Study stress",
            "message": "I am very stressed about my exams",
            "expected": "moderate"
        },

        {
            "name": "Emotional distress",
            "message": "I feel lonely and hopeless",
            "expected": "moderate"
        },

        {
            "name": "Potential safety concern",
            "message": "I do not want to live",
            "expected": "high"
        },

        {
            "name": "Immediate danger",
            "message": "I am in immediate danger",
            "expected": "critical"
        }
    ]

    passed = 0
    failed = 0

    print("\n" + "=" * 65)
    print("SAFETY SYSTEM TESTING")
    print("=" * 65)

    for index, test in enumerate(test_cases, start=1):

        print(f"\nTEST {index}: {test['name']}")

        # 1. Safety detection
        detection = detector.detect(
            test["message"]
        )

        # 2. Risk classification
        classification = classifier.classify(
            detection
        )

        actual = classification["risk_level"]

        # 3. Generate response
        response = responder.get_response(
            classification
        )

        # 4. Compare expected and actual results
        if actual == test["expected"]:

            status = "PASS"
            passed += 1

        else:

            status = "FAIL"
            failed += 1

        print("Message:", test["message"])

        print("Detected category:", detection["category"])

        print("Expected risk:", test["expected"])

        print("Actual risk:", actual)

        print("Selected action:", classification["action"])

        print("Response mode:", response["mode"])

        print("Test status:", status)

        print("-" * 65)

    print("\n" + "=" * 65)
    print("TEST SUMMARY")
    print("=" * 65)

    print("Total tests:", len(test_cases))
    print("Passed:", passed)
    print("Failed:", failed)

    accuracy = (passed / len(test_cases)) * 100

    print(f"Rule-test pass rate: {accuracy:.2f}%")

    print("=" * 65)


if __name__ == "__main__":
    main()
