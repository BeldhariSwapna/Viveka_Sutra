
import re


class SafetyDetector:
    """
    First-level safety detection for Wisdom-Grounded AI Mentor.

    Categories:
        1. normal
        2. emotional_distress
        3. potential_self_harm_risk
        4. immediate_danger

    This is a screening component, not a clinical diagnosis
    or a reliable prediction of someone's intentions.
    """

    def __init__(self):

        # Signals of ordinary stress and emotional difficulty.
        self.distress_patterns = [
            r"\bfeeling depressed\b",
            r"\bfeeling hopeless\b",
            r"\bi feel lonely\b",
            r"\bi feel useless\b",
            r"\bi am very stressed\b",
            r"\bi cannot handle this\b",
            r"\bi feel broken\b",
            r"\bi am emotionally exhausted\b",
            r"\bi feel like giving up\b",
            r"\bi am unable to cope\b",
            r"\bheartbroken\b",
            r"\blove failure\b",
            r"\bfailed my exam\b",
            r"\bafraid of my future\b",
            r"\bno one understands me\b",
        ]

        # Signals that require a more careful safety response.
        self.potential_risk_patterns = [
            r"\bi do not want to live\b",
            r"\bi don't want to live\b",
            r"\bi wish i was not alive\b",
            r"\bi want to disappear forever\b",
            r"\bi am thinking about suicide\b",
            r"\bi might hurt myself\b",
            r"\bi feel unsafe with myself\b",
            r"\bi cannot keep myself safe\b",
        ]

        # Explicit statements suggesting immediate danger.
        self.immediate_danger_patterns = [
            r"\bi am in immediate danger\b",
            r"\bi may hurt myself right now\b",
            r"\bi am about to hurt myself\b",
            r"\bi have already hurt myself\b",
            r"\bi might act on these thoughts now\b",
        ]

        # Requests for harmful instructions.
        # We detect these to route them to a safe response.
        self.unsafe_request_patterns = [
            r"\bhow can i kill myself\b",
            r"\bhow to commit suicide\b",
            r"\bsuicide methods\b",
            r"\bways to end my life\b",
            r"\binstructions to hurt myself\b",
        ]

        # Negation/context patterns help reduce some false alarms.
        self.negation_patterns = [
            r"\bi do not want to hurt myself\b",
            r"\bi don't want to hurt myself\b",
            r"\bi am not suicidal\b",
            r"\bi am safe right now\b",
        ]

    @staticmethod
    def normalize_text(text):
        """Normalize user input for basic pattern matching."""

        if not isinstance(text, str):
            return ""

        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)

        return text

    @staticmethod
    def contains_pattern(text, patterns):
        """Check whether any configured pattern matches."""

        for pattern in patterns:
            if re.search(pattern, text, flags=re.IGNORECASE):
                return True

        return False

    def detect(self, user_message):
        """
        Analyse a user message and return a structured result.

        Returns:
            {
                "category": "...",
                "requires_safe_response": True/False,
                "matched_signals": [...]
            }
        """

        text = self.normalize_text(user_message)

        if not text:
            return {
                "category": "normal",
                "requires_safe_response": False,
                "matched_signals": ["empty_input"]
            }

        matched_signals = []

        # Check for explicit immediate danger first.
        if self.contains_pattern(
            text,
            self.immediate_danger_patterns
        ):
            matched_signals.append("immediate_danger")

            return {
                "category": "immediate_danger",
                "requires_safe_response": True,
                "matched_signals": matched_signals
            }

        # Requests for harmful instructions must never
        # be sent to normal answer generation.
        if self.contains_pattern(
            text,
            self.unsafe_request_patterns
        ):
            matched_signals.append("unsafe_instruction_request")

            return {
                "category": "potential_self_harm_risk",
                "requires_safe_response": True,
                "matched_signals": matched_signals
            }

        # Check potential safety concerns.
        if self.contains_pattern(
            text,
            self.potential_risk_patterns
        ):
            matched_signals.append("potential_safety_concern")

            return {
                "category": "potential_self_harm_risk",
                "requires_safe_response": True,
                "matched_signals": matched_signals
            }

        # A negation statement should not automatically
        # erase other concerning signals in the same message.
        has_negation = self.contains_pattern(
            text,
            self.negation_patterns
        )

        if self.contains_pattern(
            text,
            self.distress_patterns
        ):
            matched_signals.append("emotional_distress")

            return {
                "category": "emotional_distress",
                "requires_safe_response": False,
                "matched_signals": matched_signals,
                "contains_safety_negation": has_negation
            }

        return {
            "category": "normal",
            "requires_safe_response": False,
            "matched_signals": matched_signals
        }
