import re
import time

from src.retrieval.search import WisdomRetriever
from src.retrieval.reranker import WisdomReranker
from src.generation.query_analyzer import QueryAnalyzer
from src.retrieval.wisdom_gate import WisdomRelevanceGate
from src.retrieval.embedder import WisdomEmbedder


class ContextualRetriever:

    RERANK_CANDIDATES = 6
    FINAL_PASSAGES = 5

    # Exclude a known OCR-corrupted passage.
    EXCLUDED_PASSAGES = {
        ("Ramayana", 960, 960)
    }

    # These modes must never reach unrestricted answer generation.
    NON_WISDOM_MODES = {
        "informational",
        "general_conversation"
    }

    def __init__(self):

        print("\nInitializing Contextual Retriever...")

        self.embedder = WisdomEmbedder()

        self.retriever = WisdomRetriever(
            top_k=10,
            embedder=self.embedder
        )

        self.reranker = WisdomReranker()

        self.analyzer = QueryAnalyzer()

        self.wisdom_gate = WisdomRelevanceGate(
            threshold=0.55,
            margin=0.15,
            embedder=self.embedder
        )

        print("Contextual Retriever initialized.")

    # =========================================================
    # 1. EXCLUDED PASSAGE CHECK
    # =========================================================

    @classmethod
    def is_excluded_passage(cls, result):

        try:

            passage_key = (
                result.get("source_name"),
                int(result.get("page_start")),
                int(result.get("page_end"))
            )

            return passage_key in cls.EXCLUDED_PASSAGES

        except (TypeError, ValueError):

            return False

    # =========================================================
    # 2. CONVERSATION HISTORY
    # =========================================================

    @staticmethod
    def get_recent_history(
        conversation_history,
        limit=10
    ):

        if not isinstance(conversation_history, list):
            return []

        if not conversation_history:
            return []

        return conversation_history[-limit:]

    # =========================================================
    # 3. FOLLOW-UP DETECTION
    # =========================================================

    @staticmethod
    def is_likely_follow_up(query):

        normalized = " ".join(
            str(query).casefold().strip().split()
        )

        exact_follow_ups = {

            "why",
            "how",
            "what about that",
            "and then",
            "second option",
            "first option",
            "the second one",
            "the first one",
            "that one",
            "explain more",
            "tell me more",
            "go on",
            "continue",
            "what about it",
            "can you explain",
            "please explain more"
        }

        if normalized in exact_follow_ups:
            return True

        starters = (

            "what about ",
            "how about ",
            "and ",
            "also ",
            "why ",
            "how does that ",
            "what does that ",
            "can you explain that",
            "could you explain that",
            "elaborate "
        )

        if normalized.startswith(starters):
            return True

        words = normalized.split()

        references = {

            "it",
            "its",
            "they",
            "them",
            "their",
            "that",
            "those",
            "these",
            "there"
        }

        return (
            len(words) <= 10
            and bool(references.intersection(words))
        )

    # =========================================================
    # 4. NUMERIC SCORE NORMALIZATION
    # =========================================================

    @staticmethod
    def safe_score(value):

        try:
            return float(value)

        except (TypeError, ValueError):

            return float("-inf")

    # =========================================================
    # 5. MERGE RESULTS
    # =========================================================

    @classmethod
    def merge_results(
        cls,
        original_results,
        contextual_results
    ):

        merged = {}

        for search_type, results in (

            ("original", original_results),
            ("contextual", contextual_results)

        ):

            for result in results:

                text = str(
                    result.get("text", "")
                ).strip()

                key = (

                    result.get("source_name", ""),
                    result.get("page_start"),
                    result.get("page_end"),
                    " ".join(text.split())

                )

                if key not in merged:

                    candidate = dict(result)

                    candidate["retrieved_by"] = [
                        search_type
                    ]

                    merged[key] = candidate

                else:

                    existing = merged[key]

                    if search_type not in existing["retrieved_by"]:

                        existing["retrieved_by"].append(
                            search_type
                        )

                    existing_score = cls.safe_score(
                        existing.get("similarity_score")
                    )

                    new_score = cls.safe_score(
                        result.get("similarity_score")
                    )

                    if new_score > existing_score:

                        existing["similarity_score"] = (
                            result.get("similarity_score")
                        )

        return list(merged.values())

    # =========================================================
    # 6. EMPTY WISDOM RESULT
    # =========================================================

    @staticmethod
    def empty_wisdom_result(
        query,
        understanding,
        gate_result,
        response_mode="domain_restricted",
        resolved_query=None
    ):

        return {

            "original_query": query,

            "resolved_query": (
                resolved_query or query
            ),

            "understanding": understanding,

            "contextual_query": "",

            "original_results": [],

            "contextual_results": [],

            "initial_results": [],

            "reranked_results": [],

            "wisdom_relevant": False,

            "response_mode": response_mode,

            "gate_category": gate_result.get(
                "category",
                "ambiguous"
            ),

            "gate_result": gate_result
        }

    # =========================================================
    # 7. NORMALIZE ANALYZER RESPONSE MODE
    # =========================================================

    @staticmethod
    def normalize_analyzer_mode(understanding):

        if not isinstance(understanding, dict):
            return "clarification_needed"

        response_mode = understanding.get(
            "response_mode",
            "clarification_needed"
        )

        if not isinstance(response_mode, str):
            return "clarification_needed"

        return response_mode.strip().casefold()

    # =========================================================
    # 8. WISDOM ROUTING OVERRIDE
    # =========================================================

    @staticmethod
    def apply_wisdom_routing(understanding):

        """
        Emotional situations that pass the safety check
        can be routed to wisdom-grounded guidance.

        QueryAnalyzer only classifies the user's intent.
        It does not generate the final mentor response.
        """

        if not isinstance(understanding, dict):
            return None

        understanding = dict(understanding)

        understanding["response_mode"] = (
            "wisdom_guidance"
        )

        understanding["wisdom_relevant"] = True

        return understanding

    # =========================================================
    # 9. LOCAL CLARIFICATION RESULT
    # =========================================================

    def clarification_result(
        self,
        query,
        gate_result,
        understanding=None
    ):

        print(
            "\n[DOMAIN FILTER] Query is ambiguous."
        )

        print(
            "[DOMAIN FILTER] Asking for clarification."
        )

        return self.empty_wisdom_result(

            query=query,

            understanding=understanding,

            gate_result=gate_result,

            response_mode="clarification_needed"

        )

    # =========================================================
    # 10. MAIN SEARCH
    # =========================================================

    def search(
        self,
        query,
        conversation_history=None
    ):

        total_start = time.perf_counter()

        query = str(query or "").strip()

        # -----------------------------------------------------
        # EMPTY QUERY
        # -----------------------------------------------------

        if not query:

            empty_gate_result = {

                "category": "ambiguous",

                "wisdom_relevant": False,

                "wisdom_score": 0.0,

                "general_score": 0.0,

                "margin": 0.0,

                "reason": "empty_query"

            }

            return self.empty_wisdom_result(

                query=query,

                understanding=None,

                gate_result=empty_gate_result,

                response_mode="clarification_needed"

            )

        recent_history = self.get_recent_history(
            conversation_history
        )

        has_history = bool(recent_history)

        # =====================================================
        # STEP 1: LOCAL WISDOM RELEVANCE GATE
        # =====================================================

        gate_start = time.perf_counter()

        gate_result = self.wisdom_gate.check(query)

        gate_time = (
            time.perf_counter() - gate_start
        )

        gate_category = gate_result.get(
            "category",
            "ambiguous"
        )

        print(
            "\n========== WISDOM RELEVANCE GATE =========="
        )

        print("Category:", gate_category)

        print(
            "Wisdom score:",
            round(
                gate_result.get("wisdom_score", 0.0),
                4
            )
        )

        print(
            "General score:",
            round(
                gate_result.get("general_score", 0.0),
                4
            )
        )

        print(
            "Margin:",
            round(
                gate_result.get("margin", 0.0),
                4
            )
        )

        print(
            "Reason:",
            gate_result.get("reason")
        )

        print(
            f"[TIMING] Wisdom gate: "
            f"{gate_time:.2f} seconds.",
            flush=True
        )

        # =====================================================
        # STEP 2: STRICT GENERAL QUESTION REJECTION
        # =====================================================

        # IMPORTANT:
        # General questions are rejected immediately.
        # Conversation history must NOT override this rule.
        #
        # Examples:
        # - What is the capital of India?
        # - Who is the Prime Minister?
        # - Write a Python program.
        # - Explain Newton's laws.
        # - What is 25 x 40?
        # - What is the latest cricket score?

        if gate_category == "general":

            print(
                "\n[DOMAIN FILTER] General question detected."
            )

            print(
                "[DOMAIN FILTER] QueryAnalyzer skipped."
            )

            print(
                "[DOMAIN FILTER] FAISS retrieval skipped."
            )

            print(
                "[DOMAIN FILTER] Wisdom generation skipped."
            )

            print(
                "[DOMAIN FILTER] General answer generation "
                "must remain blocked."
            )

            print(
                f"[TIMING] Total routing time: "
                f"{time.perf_counter() - total_start:.2f} seconds.",
                flush=True
            )

            return self.empty_wisdom_result(

                query=query,

                understanding=None,

                gate_result=gate_result,

                response_mode="domain_restricted"

            )

        # =====================================================
        # STEP 3: FOLLOW-UP DETECTION
        # =====================================================

        is_follow_up = self.is_likely_follow_up(
            query
        )

        # Only analyze:
        # 1. Ambiguous queries when conversation history exists.
        # 2. Wisdom-related follow-ups when history exists.
        #
        # General queries have already been rejected above.

        should_analyze = (

            has_history

            and (

                gate_category == "ambiguous"

                or (
                    gate_category == "wisdom"
                    and is_follow_up
                )

            )

        )

        print(
            "\n========== FOLLOW-UP DETECTION =========="
        )

        print("Has history:", has_history)

        print("Is follow-up:", is_follow_up)

        print("Should analyze:", should_analyze)

        # =====================================================
        # STEP 4: AMBIGUOUS QUERY WITHOUT HISTORY
        # =====================================================

        if (
            gate_category == "ambiguous"
            and not has_history
        ):

            print(
                "\n[DOMAIN FILTER] Ambiguous query without history."
            )

            print(
                "[DOMAIN FILTER] QueryAnalyzer skipped."
            )

            print(
                "[DOMAIN FILTER] Local clarification required."
            )

            return self.clarification_result(

                query=query,

                gate_result=gate_result

            )

        # =====================================================
        # STEP 5: QUERY ANALYSIS
        # =====================================================

        if should_analyze:

            print(
                "\n[QUERY ANALYSIS] Context analysis required."
            )

            print(
                "[QUERY ANALYSIS] Previous conversation found."
            )

            analyzer_start = time.perf_counter()

            try:

                understanding = self.analyzer.analyze(

                    query,

                    recent_history

                )

            except Exception as error:

                print(
                    "\n[QUERY ANALYSIS ERROR]",
                    str(error)
                )

                print(
                    "[QUERY ANALYSIS] Safe clarification returned."
                )

                return self.clarification_result(

                    query=query,

                    gate_result=gate_result

                )

            analyzer_time = (
                time.perf_counter() - analyzer_start
            )

            print(
                f"[TIMING] Gemini query analysis: "
                f"{analyzer_time:.2f} seconds.",
                flush=True
            )

            print(
                "\n========== QUERY UNDERSTANDING =========="
            )

            print(understanding)

            # -------------------------------------------------
            # Validate analyzer output
            # -------------------------------------------------

            if not isinstance(understanding, dict):

                print(
                    "\n[QUERY ANALYSIS] Invalid analyzer response."
                )

                return self.clarification_result(

                    query=query,

                    gate_result=gate_result

                )

            response_mode = self.normalize_analyzer_mode(
                understanding
            )

            # -------------------------------------------------
            # CASE A: WISDOM GUIDANCE
            # -------------------------------------------------

            if response_mode == "wisdom_guidance":

                print(
                    "\n[DOMAIN ROUTING] Wisdom guidance confirmed."
                )

            # -------------------------------------------------
            # CASE B: EMOTIONAL SUPPORT
            # -------------------------------------------------

            elif response_mode == "emotional_support":

                print(
                    "\n[DOMAIN ROUTING] Emotional situation detected."
                )

                print(
                    "[DOMAIN ROUTING] Routing to wisdom guidance."
                )

                understanding = self.apply_wisdom_routing(
                    understanding
                )

            # -------------------------------------------------
            # CASE C: CLARIFICATION
            # -------------------------------------------------

            elif response_mode == "clarification_needed":

                print(
                    "\n[DOMAIN ROUTING] Clarification required."
                )

                return self.empty_wisdom_result(

                    query=query,

                    understanding=understanding,

                    gate_result=gate_result,

                    response_mode="clarification_needed",

                    resolved_query=understanding.get(
                        "resolved_query",
                        query
                    )

                )

            # -------------------------------------------------
            # CASE D: GENERAL / INFORMATIONAL
            # -------------------------------------------------

            elif response_mode in self.NON_WISDOM_MODES:

                print(
                    "\n[DOMAIN FILTER] Non-wisdom intent detected."
                )

                print(
                    "[DOMAIN FILTER] FAISS retrieval skipped."
                )

                return self.empty_wisdom_result(

                    query=query,

                    understanding=understanding,

                    gate_result=gate_result,

                    response_mode="domain_restricted",

                    resolved_query=understanding.get(
                        "resolved_query",
                        query
                    )

                )

            # -------------------------------------------------
            # CASE E: UNKNOWN MODE
            # -------------------------------------------------

            else:

                print(
                    "\n[DOMAIN FILTER] Unknown response mode."
                )

                print(
                    "[DOMAIN FILTER] Rejecting uncertain routing."
                )

                return self.empty_wisdom_result(

                    query=query,

                    understanding=understanding,

                    gate_result=gate_result,

                    response_mode="clarification_needed"

                )

        else:

            # =================================================
            # CLEAR STANDALONE WISDOM QUESTION
            # =================================================

            if gate_category != "wisdom":

                print(
                    "\n[DOMAIN FILTER] Wisdom relevance not confirmed."
                )

                return self.clarification_result(

                    query=query,

                    gate_result=gate_result

                )

            print(
                "\n[DOMAIN ROUTING] Clear wisdom question detected."
            )

            print(
                "[DOMAIN ROUTING] Query analysis skipped."
            )

            understanding = {

                "question_type": "philosophical_inquiry",

                "situation": query,

                "main_problem": query,

                "decision_conflict": (
                    "Not explicitly identified."
                ),

                "emotional_state": [],

                "emotional_context": (
                    "Not clearly specified."
                ),

                "emotional_intensity": "unknown",

                "possible_themes": [],

                "user_needs": [
                    "source_based_wisdom"
                ],

                "mentioned_constraints": [],

                "possible_next_steps": [],

                "user_goal": (
                    "Understand the wisdom-related question."
                ),

                "wisdom_relevant": True,

                "response_mode": "wisdom_guidance",

                "resolved_query": query,

                "is_follow_up": False

            }

        # =====================================================
        # STEP 6: VERIFY WISDOM ROUTING
        # =====================================================

        if (

            not isinstance(understanding, dict)

            or understanding.get("response_mode")
            != "wisdom_guidance"

            or not understanding.get(
                "wisdom_relevant",
                False
            )

        ):

            print(
                "\n[DOMAIN FILTER] Wisdom routing not confirmed."
            )

            return self.empty_wisdom_result(

                query=query,

                understanding=understanding,

                gate_result=gate_result,

                response_mode="domain_restricted"

            )

        # =====================================================
        # STEP 7: RESOLVE QUERY
        # =====================================================

        resolved_query = (
            understanding.get("resolved_query")
            or query
        )

        if not isinstance(resolved_query, str):

            resolved_query = query

        resolved_query = (
            resolved_query.strip() or query
        )

        print(
            "\n========== RESOLVED RETRIEVAL QUERY =========="
        )

        print(resolved_query)

        # =====================================================
        # STEP 8: SINGLE BATCH RETRIEVAL
        # =====================================================

        print(
            "\n========== SINGLE QUERY RETRIEVAL =========="
        )

        retrieval_start = time.perf_counter()

        try:

            search_results = self.retriever.search_batch(
                [resolved_query]
            )

            original_results = (
                search_results[0]
                if search_results
                else []
            )

        except Exception as error:

            print(
                "\n[RETRIEVAL ERROR]",
                str(error)
            )

            original_results = []

        # -----------------------------------------------------
        # Remove known OCR-corrupted passage
        # -----------------------------------------------------

        before_exclusion = len(original_results)

        original_results = [

            result

            for result in original_results

            if not self.is_excluded_passage(result)

        ]

        excluded_count = (
            before_exclusion - len(original_results)
        )

        if excluded_count:

            print(
                f"[OCR FILTER] Excluded {excluded_count} "
                "corrupted passage(s)."
            )

        print(
            "Candidates after OCR exclusion:",
            len(original_results)
        )

        retrieval_time = (
            time.perf_counter() - retrieval_start
        )

        print(
            "Retrieved candidates:",
            len(original_results)
        )

        print(
            f"[TIMING] FAISS retrieval: "
            f"{retrieval_time:.2f} seconds.",
            flush=True
        )

        # =====================================================
        # STEP 9: MERGE RESULTS
        # =====================================================

        contextual_results = []

        initial_results = self.merge_results(

            original_results,

            contextual_results

        )

        print(
            "\n========== MERGED RETRIEVAL =========="
        )

        print(
            "Unique candidates:",
            len(initial_results)
        )

        for result in initial_results:

            print(

                f"Source: {result.get('source_name')}, "

                f"Pages: {result.get('page_start')}-"
                f"{result.get('page_end')}, "

                f"Similarity: "
                f"{result.get('similarity_score', 0):.4f}"

            )

        # =====================================================
        # STEP 10: PRE-FILTER BEFORE CROSS-ENCODER
        # =====================================================

        candidates = sorted(

            initial_results,

            key=lambda item: self.safe_score(
                item.get("similarity_score")
            ),

            reverse=True

        )[:self.RERANK_CANDIDATES]

        print(
            "\nCandidates sent to cross-encoder:",
            len(candidates)
        )

        # =====================================================
        # STEP 11: CROSS-ENCODER RERANKING
        # =====================================================

        print(
            "\n========== CROSS-ENCODER RERANKING =========="
        )

        rerank_start = time.perf_counter()

        if candidates:

            try:

                reranked_results = self.reranker.rerank(

                    resolved_query,

                    candidates,

                    top_k=self.FINAL_PASSAGES

                )

            except Exception as error:

                print(
                    "\n[RERANKING ERROR]",
                    str(error)
                )

                reranked_results = []

        else:

            print(
                "[RERANKING] No candidates available."
            )

            reranked_results = []

        rerank_time = (
            time.perf_counter() - rerank_start
        )

        print(
            f"[TIMING] Cross-encoder reranking: "
            f"{rerank_time:.2f} seconds.",
            flush=True
        )

        for result in reranked_results:

            print(

                f"Source: {result.get('source_name')}, "

                f"Pages: {result.get('page_start')}-"
                f"{result.get('page_end')}, "

                f"Similarity: "
                f"{result.get('similarity_score', 0):.4f}, "

                f"Rerank: "
                f"{result.get('rerank_score', 0):.4f}"

            )

        # =====================================================
        # STEP 12: RETURN WISDOM RESULTS
        # =====================================================

        total_time = (
            time.perf_counter() - total_start
        )

        print(
            f"\n[TIMING] Total retrieval and routing time: "
            f"{total_time:.2f} seconds.",
            flush=True
        )

        return {

            "original_query": query,

            "resolved_query": resolved_query,

            "understanding": understanding,

            "contextual_query": resolved_query,

            "original_results": original_results,

            "contextual_results": contextual_results,

            "initial_results": initial_results,

            "reranked_results": reranked_results,

            "wisdom_relevant": True,

            "response_mode": "wisdom_guidance",

            "gate_category": gate_category,

            "gate_result": gate_result

        }