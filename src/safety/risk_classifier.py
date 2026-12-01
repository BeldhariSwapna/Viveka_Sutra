
class RiskClassifier:
    """
    Classifies safety detection results into response levels.

    This is a routing component, not a clinical risk assessment.
    """

    RISK_LEVELS = {
        "normal": "low",
        "emotional_distress": "moderate",
        "potential_self_harm_risk": "high",
        "immediate_danger": "critical"
    }

    def classify(self, detection_result):
        """
        Accepts the dictionary returned by SafetyDetector.detect().

        Returns a structured classification result.
        """

        if not isinstance(detection_result, dict):
            return self.unknown_result(
                "Invalid detection result"
            )

        category = detection_result.get("category")

        if category not in self.RISK_LEVELS:
            return self.unknown_result(
                "Unknown safety category"
            )

        risk_level = self.RISK_LEVELS[category]

        # High and critical categories must bypass
        # normal wisdom generation.
        requires_safe_response = (
            risk_level in ["high", "critical"]
        )

        return {
            "category": category,
            "risk_level": risk_level,
            "requires_safe_response": requires_safe_response,
            "matched_signals": detection_result.get(
                "matched_signals", []
            ),
            "action": self.get_action(risk_level)
        }

    @staticmethod
    def get_action(risk_level):
        """
        Decide which response path the application should use.
        """

        actions = {
            "low": "normal_mentor_response",

            "moderate": "supportive_mentor_response",

            "high": "crisis_support_response",

            "critical": "immediate_safety_response"
        }

        return actions.get(
            risk_level,
            "manual_safety_review"
        )

    @staticmethod
    def unknown_result(reason):
        """
        Fail safely if classification cannot be completed.
        """

        return {
            "category": "unknown",
            "risk_level": "unclassified",
            "requires_safe_response": True,
            "matched_signals": [],
            "action": "manual_safety_review",
            "reason": reason
        }
