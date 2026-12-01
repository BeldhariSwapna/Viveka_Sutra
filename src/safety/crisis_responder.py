
class CrisisResponder:
    """
    Provides safe, supportive responses for emotional distress
    and safety-related situations.

    High and critical responses are predefined.
    They do not depend on Gemini or RAG generation.
    """

    def get_response(self, classification_result):

        if not isinstance(classification_result, dict):
            return self._unknown_response()

        risk_level = classification_result.get("risk_level")

        if risk_level == "low":
            return self._normal_response()

        elif risk_level == "moderate":
            return self._emotional_support_response()

        elif risk_level == "high":
            return self._high_risk_response()

        elif risk_level == "critical":
            return self._immediate_danger_response()

        return self._unknown_response()

    @staticmethod
    def _normal_response():

        return {
            "mode": "normal",
            "message": None,
            "priority": "normal"
        }

    @staticmethod
    def _emotional_support_response():

        return {
            "mode": "emotional_support",
            "priority": "supportive",

            "message": (
                "It sounds like you are going through a difficult "
                "time. Your feelings matter, and you do not have "
                "to deal with everything at once.\n\n"

                "Try taking one small step at a time. If possible, "
                "talk to someone you trust, such as a family member, "
                "friend, teacher, or counsellor.\n\n"

                "Would you like to share what has been troubling you? "
                "I can help you think through it step by step."
            )
        }

    @staticmethod
    def _high_risk_response():

        return {
            "mode": "crisis_support",
            "priority": "high",

            "message": (
                "I am sorry that things feel so difficult right now. "
                "You deserve support, and you do not have to face "
                "this alone.\n\n"

                "Are you in immediate danger right now, or do you "
                "feel you might hurt yourself?\n\n"

                "Please reach out to someone you trust right now "
                "and tell them honestly how you are feeling. If "
                "possible, stay with that person rather than being "
                "alone.\n\n"

                "If you may act on these thoughts, contact local "
                "emergency services immediately. In India, call 112."
            )
        }

    @staticmethod
    def _immediate_danger_response():

        return {
            "mode": "immediate_safety",
            "priority": "critical",

            "message": (
                "Your immediate safety is the most important thing "
                "right now.\n\n"

                "Please contact emergency services now. In India, "
                "call 112, or ask someone nearby to call for you.\n\n"

                "Please go to a trusted person immediately, such "
                "as a family member, teacher, or another responsible "
                "adult. Tell them that you need urgent help and "
                "stay with them.\n\n"

                "Are you able to reach someone nearby right now?"
            )
        }

    @staticmethod
    def _unknown_response():

        return {
            "mode": "safety_fallback",
            "priority": "high",

            "message": (
                "I want to make sure you receive the right support. "
                "If you are feeling unsafe, please contact someone "
                "you trust or seek immediate help from local "
                "emergency services. In India, call 112 if you are "
                "in immediate danger."
            )
        }
