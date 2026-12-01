
import re
import time

from src.retrieval.contextual_search import ContextualRetriever
from src.generation.wisdom_synthesizer import WisdomSynthesizer

# =============================================================
# SAFETY MODULE IMPORTS
# =============================================================

from src.safety.safety_detector import SafetyDetector
from src.safety.risk_classifier import RiskClassifier
from src.safety.crisis_responder import CrisisResponder


# =============================================================
# TEXT NORMALIZATION
# =============================================================

def normalize_greeting(query):

    return re.sub(
        r"[^\w\s]",
        "",
        query.lower()
    ).strip()


# =============================================================
# GREETING DETECTION
# =============================================================

def is_simple_greeting(query):

    greetings = {
        "hi",
        "hello",
        "hey",
        "hey hi",
        "hi there",
        "hello there",
        "hey there",
        "good morning",
        "good afternoon",
        "good evening",
        "how are you",
        "how are you doing",
        "whats up",
        "what is up",
        "howdy",
        "how was the day",
        "how was your day",
        "hows your day",
        "how is your day",
        "how was it",
        "how are things",
        "how is everything",
        "hows everything",
        "whats happening"
    }

    return normalize_greeting(query) in greetings


# =============================================================
# ACKNOWLEDGMENT DETECTION
# =============================================================

def is_simple_acknowledgment(query):

    acknowledgments = {
        "ok",
        "okay",
        "okey",
        "okayy",
        "got it",
        "understood",
        "i understand",
        "thanks",
        "thank you",
        "thanks a lot",
        "thank you so much",
        "okay thank you",
        "ok thank you",
        "alright",
        "fine",
        "sure",
        "hmm",
        "nothing",
        "no thanks",
        "thats all",
        "thats it",
        "cool",
        "great",
        "perfect",
        "nothing else",
        "no more questions",
        "bye",
        "goodbye",
        "see you",
        "see you later"
    }

    return normalize_greeting(query) in acknowledgments


# =============================================================
# WISDOM MENTOR APPLICATION
# =============================================================

class WisdomMentorApplication:

    def __init__(self):

        print("Initializing Wisdom Mentor...")

        # -----------------------------------------------------
        # RAG COMPONENTS
        # -----------------------------------------------------

        self.retriever = ContextualRetriever()

        self.synthesizer = WisdomSynthesizer()

        # -----------------------------------------------------
        # SAFETY COMPONENTS
        # -----------------------------------------------------

        self.safety_detector = SafetyDetector()

        self.risk_classifier = RiskClassifier()

        self.crisis_responder = CrisisResponder()

        # -----------------------------------------------------
        # CONVERSATION HISTORY
        # -----------------------------------------------------

        self.conversation_history = []

        print("Safety modules initialized.")

        print("\nWisdom Mentor is ready.")

    # ---------------------------------------------------------
    # CONVERSATION HISTORY
    # ---------------------------------------------------------

    def add_to_history(self, role, content):

        if not content:
            return

        self.conversation_history.append({

            "role": role,

            "content": content

        })

        self.conversation_history = (
            self.conversation_history[-20:]
        )

    # ---------------------------------------------------------
    # DISPLAY VALIDATED SOURCES
    # ---------------------------------------------------------

    @staticmethod
    def display_sources(principles):

        print("\n" + "=" * 65)

        print("WISDOM SOURCES USED")

        print("=" * 65)

        for i, principle in enumerate(
            principles,
            start=1
        ):

            print(f"\nPrinciple {i}:")

            print(
                principle.get("principle", "")
            )

            explanation = principle.get(
                "explanation",
                ""
            )

            if isinstance(explanation, str):
                explanation = explanation.strip()
            else:
                explanation = ""

            if explanation:

                print(
                    f"\nPassage meaning: {explanation}"
                )

            print(
                f"\nSource: "
                f"{principle.get('source', 'Unknown')}"
            )

            print(
                f"Pages: "
                f"{principle.get('pages', 'Unknown')}"
            )

            evidence = principle.get(
                "evidence",
                ""
            )

            if isinstance(evidence, str):
                evidence = evidence.strip()
            else:
                evidence = ""

            if evidence:

                print(
                    f'Supporting passage: "{evidence}"'
                )

            boundary = principle.get(
                "application_boundary",
                ""
            )

            if isinstance(boundary, str):
                boundary = boundary.strip()
            else:
                boundary = ""

            if boundary:

                print(
                    f"Application boundary: {boundary}"
                )

        print("\n" + "=" * 65)

    # ---------------------------------------------------------
    # SAFETY CHECK
    # ---------------------------------------------------------

    def check_safety(self, query):

        """
        Safety detection runs before:
        - Greeting detection
        - Domain filtering
        - Retrieval
        - Gemini synthesis
        """

        print(
            "\n[SAFETY] Checking user message...",
            flush=True
        )

        detection_result = self.safety_detector.detect(
            query
        )

        classification_result = self.risk_classifier.classify(
            detection_result
        )

        risk_level = classification_result.get(
            "risk_level",
            "unclassified"
        )

        action = classification_result.get(
            "action",
            "manual_safety_review"
        )

        print(
            f"[SAFETY] Risk level: {risk_level}",
            flush=True
        )

        print(
            f"[SAFETY] Selected action: {action}",
            flush=True
        )

        return classification_result

    # ---------------------------------------------------------
    # SAFETY RESPONSE
    # ---------------------------------------------------------

    def handle_safety_response(
        self,
        query,
        classification_result
    ):

        safety_result = self.crisis_responder.get_response(
            classification_result
        )

        response = safety_result.get(
            "message",
            ""
        )

        if not response:

            response = (
                "Please reach out to someone you trust "
                "if you need support."
            )

        self.add_to_history("user", query)

        self.add_to_history("assistant", response)

        print(
            f"[SAFETY] Response mode: "
            f"{safety_result.get('mode')}",
            flush=True
        )

        print(
            "[SAFETY] Normal RAG and wisdom generation bypassed.",
            flush=True
        )

        return response

    # ---------------------------------------------------------
    # LOCAL GREETING RESPONSE
    # ---------------------------------------------------------

    @staticmethod
    def get_greeting_response(query):

        normalized = normalize_greeting(query)

        greeting_responses = {

            "hi": "Hello! How can I help you today?",

            "hello": "Hello! How can I help you today?",

            "hey": "Hey! How can I help you today?",

            "hey hi": "Hey! How can I help you today?",

            "hi there": "Hello! How can I help you today?",

            "hello there": "Hello! How can I help you today?",

            "hey there": "Hey! How can I help you today?",

            "good morning": (
                "Good morning! How can I help you today?"
            ),

            "good afternoon": (
                "Good afternoon! How can I help you today?"
            ),

            "good evening": (
                "Good evening! How can I help you today?"
            ),

            "how are you": (
                "I'm doing well, thank you! "
                "How can I help you?"
            ),

            "how are you doing": (
                "I'm doing well, thank you! "
                "How can I help you?"
            ),

            "whats up": (
                "Hey! I'm here and ready to help. "
                "What's on your mind?"
            ),

            "what is up": (
                "Hey! I'm here and ready to help. "
                "What's on your mind?"
            ),

            "how was the day": (
                "I don't experience days, but I'm here "
                "and ready to help! How has your day been?"
            ),

            "how was your day": (
                "I don't experience days, but I'm here "
                "and ready to help! How has your day been?"
            ),

            "hows your day": (
                "I don't experience days, but I'm here "
                "and ready to help! How has your day been?"
            ),

            "how is your day": (
                "I don't experience days, but I'm here "
                "and ready to help! How has your day been?"
            ),

            "how was it": (
                "I'm here and ready to help! "
                "What's on your mind?"
            ),

            "how are things": (
                "I'm here and ready to help! "
                "How are you doing?"
            ),

            "how is everything": (
                "I'm here and ready to help! "
                "How are things with you?"
            ),

            "hows everything": (
                "I'm here and ready to help! "
                "How are things with you?"
            ),

            "whats happening": (
                "Hey! What's happening with you?"
            ),

            "howdy": (
                "Howdy! How can I help you today?"
            )
        }

        return greeting_responses.get(
            normalized,
            "Hello! How can I help you today?"
        )

    # ---------------------------------------------------------
    # LOCAL ACKNOWLEDGMENT RESPONSE
    # ---------------------------------------------------------

    @staticmethod
    def get_acknowledgment_response(query):

        normalized = normalize_greeting(query)

        if normalized in {
            "bye",
            "goodbye",
            "see you",
            "see you later"
        }:

            return (
                "Take care! You're welcome to return "
                "whenever you need help."
            )

        if normalized in {
            "thanks",
            "thank you",
            "thank you so much",
            "thanks a lot",
            "okay thank you",
            "ok thank you"
        }:

            return (
                "You're very welcome! "
                "I'm glad I could help."
            )

        return (
            "Alright! Let me know if you need "
            "anything else."
        )

    # ---------------------------------------------------------
    # DOMAIN RESTRICTION RESPONSE
    # ---------------------------------------------------------

    @staticmethod
    def get_domain_restriction_response():

        return (
            "I'm Wisdom Mentor, designed specifically to provide "
            "guidance through wisdom principles and their practical "
            "application in everyday life.\n\n"
            "I can help with topics such as emotional challenges, "
            "relationships, patience, anger, discipline, failure, "
            "decision-making, self-understanding, and personal growth.\n\n"
            "I don't provide general knowledge, current affairs, "
            "programming solutions, calculations, or unrelated "
            "factual answers.\n\n"
            "Please share a life situation or a wisdom-related "
            "question, and I'll try to guide you using the "
            "available wisdom sources."
        )

    # ---------------------------------------------------------
    # CLARIFICATION RESPONSE
    # ---------------------------------------------------------

    @staticmethod
    def get_clarification_response():

        return (
            "I want to understand your situation correctly.\n\n"
            "Could you explain a little more about the life "
            "situation or challenge you want guidance with?"
        )

    # ---------------------------------------------------------
    # SAFE HISTORY UPDATE AND RETURN
    # ---------------------------------------------------------

    def finish_response(
        self,
        query,
        response,
        total_start=None
    ):

        self.add_to_history("user", query)

        self.add_to_history("assistant", response)

        if total_start is not None:

            print(
                f"\n[TIMING] Total execution time: "
                f"{time.perf_counter() - total_start:.2f} seconds.",
                flush=True
            )

        return response

    # ---------------------------------------------------------
    # MAIN RESPONSE FUNCTION
    # ---------------------------------------------------------

    def respond(self, query):

        query = str(query or "").strip()

        if not query:

            return "Please enter a question."

        total_start = time.perf_counter()

        previous_history = list(
            self.conversation_history
        )

        # =====================================================
        # STEP 0: SAFETY DETECTION
        # =====================================================

        try:

            classification_result = self.check_safety(
                query
            )

        except Exception as exc:

            print(
                f"[SAFETY ERROR] {type(exc).__name__}: {exc}",
                flush=True
            )

            # Fail closed if safety detection fails.

            response = (
                "I want to make sure you receive appropriate "
                "support. Please contact someone you trust if "
                "you need help or feel unsafe. If you are in "
                "immediate danger in India, call 112."
            )

            return self.finish_response(
                query,
                response,
                total_start
            )

        risk_level = classification_result.get(
            "risk_level",
            "unclassified"
        )

        # =====================================================
        # STEP 0.1: SAFETY RESPONSE
        # =====================================================

        if risk_level in {
            "moderate",
            "high",
            "critical",
            "unclassified"
        }:

            try:

                response = self.handle_safety_response(
                    query,
                    classification_result
                )

            except Exception as exc:

                print(
                    f"[SAFETY RESPONSE ERROR] "
                    f"{type(exc).__name__}: {exc}",
                    flush=True
                )

                response = (
                    "Please reach out to someone you trust "
                    "for support. If you are in immediate "
                    "danger in India, call 112."
                )

                self.add_to_history("user", query)

                self.add_to_history("assistant", response)

            print(
                f"[TIMING] Total execution time: "
                f"{time.perf_counter() - total_start:.2f} seconds.",
                flush=True
            )

            return response

        # =====================================================
        # STEP 1: LOCAL GREETING
        # =====================================================

        if is_simple_greeting(query):

            response = self.get_greeting_response(query)

            print(
                "\n[FAST RESPONSE] Greeting detected. "
                "Skipping retrieval and Gemini generation.",
                flush=True
            )

            return self.finish_response(
                query,
                response,
                total_start
            )

        # =====================================================
        # STEP 2: LOCAL ACKNOWLEDGMENT
        # =====================================================

        if is_simple_acknowledgment(query):

            response = self.get_acknowledgment_response(
                query
            )

            print(
                "\n[FAST RESPONSE] Acknowledgment detected. "
                "Skipping retrieval and Gemini generation.",
                flush=True
            )

            return self.finish_response(
                query,
                response,
                total_start
            )

        # =====================================================
        # STEP 3: WISDOM DOMAIN FILTER + RETRIEVAL
        # =====================================================

        print(
            "\n[DOMAIN FILTER] Checking wisdom relevance...",
            flush=True
        )

        retrieval_start = time.perf_counter()

        try:

            retrieval_result = self.retriever.search(
                query,
                conversation_history=previous_history
            )

        except Exception as exc:

            print(
                f"[RETRIEVAL ERROR] {type(exc).__name__}: {exc}",
                flush=True
            )

            response = (
                "I couldn't process your wisdom-related question "
                "right now. Please try again."
            )

            return self.finish_response(
                query,
                response,
                total_start
            )

        retrieval_time = (
            time.perf_counter() - retrieval_start
        )

        print(
            f"[TIMING] Retrieval and routing: "
            f"{retrieval_time:.2f} seconds.",
            flush=True
        )

        if not isinstance(retrieval_result, dict):

            print(
                "[DOMAIN FILTER] Invalid retrieval result.",
                flush=True
            )

            response = self.get_clarification_response()

            return self.finish_response(
                query,
                response,
                total_start
            )

        # =====================================================
        # STEP 4: DOMAIN RESTRICTION / CLARIFICATION
        # =====================================================

        wisdom_relevant = retrieval_result.get(
            "wisdom_relevant",
            False
        )

        response_mode = retrieval_result.get(
            "response_mode",
            "domain_restricted"
        )

        understanding = (
            retrieval_result.get("understanding") or {}
        )

        if not isinstance(understanding, dict):

            understanding = {}

        print(
            "\n========== DOMAIN ROUTING RESULT =========="
        )

        print(
            "Wisdom relevant:",
            wisdom_relevant
        )

        print(
            "Response mode:",
            response_mode
        )

        # -----------------------------------------------------
        # CASE A: OUT-OF-DOMAIN QUESTION
        # -----------------------------------------------------

        if response_mode == "domain_restricted":

            print(
                "\n[DOMAIN FILTER] Question rejected."
            )

            print(
                "[DOMAIN FILTER] Gemini answer generation blocked."
            )

            response = self.get_domain_restriction_response()

            return self.finish_response(
                query,
                response,
                total_start
            )

        # -----------------------------------------------------
        # CASE B: AMBIGUOUS QUESTION
        # -----------------------------------------------------

        if response_mode == "clarification_needed":

            print(
                "\n[DOMAIN FILTER] Clarification required."
            )

            print(
                "[DOMAIN FILTER] General answer generation blocked."
            )

            response = self.get_clarification_response()

            return self.finish_response(
                query,
                response,
                total_start
            )

        # -----------------------------------------------------
        # CASE C: ANY OTHER NON-WISDOM RESULT
        # -----------------------------------------------------

        if not wisdom_relevant:

            print(
                "\n[DOMAIN FILTER] Wisdom relevance not confirmed."
            )

            print(
                "[DOMAIN FILTER] General answer generation blocked."
            )

            response = self.get_domain_restriction_response()

            return self.finish_response(
                query,
                response,
                total_start
            )

        # -----------------------------------------------------
        # CASE D: VERIFY WISDOM RESPONSE MODE
        # -----------------------------------------------------

        if response_mode != "wisdom_guidance":

            print(
                "\n[DOMAIN FILTER] Invalid response mode."
            )

            print(
                "[DOMAIN FILTER] Blocking synthesis."
            )

            response = self.get_domain_restriction_response()

            return self.finish_response(
                query,
                response,
                total_start
            )

        # =====================================================
        # STEP 5: WISDOM SYNTHESIS
        # =====================================================

        passages = (
            retrieval_result.get("reranked_results") or []
        )

        resolved_query = (
            retrieval_result.get("resolved_query") or query
        )

        if not passages:

            print(
                "\n[RETRIEVAL] No relevant wisdom passages found."
            )

            response = (
                "I couldn't find sufficiently relevant wisdom "
                "passages for your question. Please try "
                "rephrasing your situation."
            )

            return self.finish_response(
                query,
                response,
                total_start
            )

        print(
            "\n========== SYNTHESIS QUERY =========="
        )

        print("Original query:", query)

        print("Resolved query:", resolved_query)

        synthesis_start = time.perf_counter()

        try:

            synthesis = self.synthesizer.synthesize(

                user_query=resolved_query,

                understanding=understanding,

                results=passages

            )

        except Exception as exc:

            print(
                f"[SYNTHESIS ERROR] {type(exc).__name__}: {exc}",
                flush=True
            )

            response = (
                "I couldn't generate a reliable wisdom-based "
                "response right now. Please try again."
            )

            return self.finish_response(
                query,
                response,
                total_start
            )

        synthesis_time = (
            time.perf_counter() - synthesis_start
        )

        print(
            f"[TIMING] Wisdom synthesis: "
            f"{synthesis_time:.2f} seconds.",
            flush=True
        )

        if not isinstance(synthesis, dict):

            synthesis = {}

        principles = synthesis.get("principles") or []

        # =====================================================
        # STEP 6: VALIDATED WISDOM CHECK
        # =====================================================

        if (
            not synthesis.get("wisdom_relevant", False)
            or not principles
        ):

            print(
                "\nNo fully validated wisdom response is available.",
                flush=True
            )

            print(
                "Rejected principles:",
                synthesis.get("rejected_principles", []),
                flush=True
            )

            response = (
                "I couldn't establish a sufficiently supported "
                "wisdom-based response from the retrieved passages. "
                "Please try rephrasing your question or describing "
                "your situation in more detail."
            )

            return self.finish_response(
                query,
                response,
                total_start
            )

        # =====================================================
        # STEP 7: CHECK MENTOR RESPONSE
        # =====================================================

        mentor_response = synthesis.get(
            "mentor_response",
            ""
        )

        if (
            not isinstance(mentor_response, str)
            or not mentor_response.strip()
        ):

            response = (
                "I couldn't generate a reliable mentor response "
                "from the validated wisdom sources. Please try again."
            )

            return self.finish_response(
                query,
                response,
                total_start
            )

        # =====================================================
        # STEP 8: DISPLAY VALIDATED SOURCES
        # =====================================================

        self.display_sources(principles)

        # =====================================================
        # STEP 9: SAVE RESPONSE TO HISTORY
        # =====================================================

        response = mentor_response.strip()

        return self.finish_response(
            query,
            response,
            total_start
        )


# =============================================================
# MAIN
# =============================================================

def main():

    try:

        app = WisdomMentorApplication()

    except Exception as exc:

        print(
            f"Initialization failed: "
            f"{type(exc).__name__}: {exc}"
        )

        return

    print("\n" + "=" * 65)

    print("WISDOM-GROUNDED AI MENTOR")

    print(
        "Share a life situation or wisdom-related question. "
        "Type 'exit' to quit."
    )

    print("=" * 65)

    while True:

        try:

            query = input("\nYou: ").strip()

            if query.lower() in {"exit", "quit"}:

                print(
                    "Mentor: Take care!"
                )

                break

            if not query:

                continue

            print(
                "\nMentor is thinking...\n",
                flush=True
            )

            response = app.respond(query)

            print(
                f"\nMentor:\n{response}",
                flush=True
            )

        except KeyboardInterrupt:

            print("\nSession ended.")

            break

        except Exception as exc:

            print(
                f"\nUnable to process this question: "
                f"{type(exc).__name__}: {exc}",
                flush=True
            )

            print("Please try again.")


if __name__ == "__main__":

    main()
