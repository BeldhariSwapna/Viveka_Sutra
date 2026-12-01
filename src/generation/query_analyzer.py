
import json

from src.generation.gemini_client import (
    create_gemini_client,
    GEMINI_MODEL
)


# =========================================================
# 1. SAFE JSON PARSING
# =========================================================

def parse_json_object(response_text, component_name):
    """
    Safely extract and parse a JSON object from Gemini output.
    Supports Markdown fences and text before JSON.
    """

    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError(
            f"{component_name} returned an empty response."
        )

    cleaned = response_text.strip()

    if cleaned.startswith("```"):

        lines = cleaned.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        cleaned = "\n".join(lines).strip()

    json_start = cleaned.find("{")

    if json_start == -1:
        raise ValueError(
            f"{component_name} did not return a JSON object."
        )

    json_text = cleaned[json_start:]

    decoder = json.JSONDecoder()

    try:
        data, _ = decoder.raw_decode(json_text)

    except json.JSONDecodeError as strict_error:

        try:
            data, _ = json.JSONDecoder(
                strict=False
            ).raw_decode(json_text)

        except json.JSONDecodeError as relaxed_error:

            raise ValueError(
                f"{component_name} returned malformed JSON. "
                f"Strict parsing: {strict_error.msg}. "
                f"Relaxed parsing: {relaxed_error.msg}."
            ) from relaxed_error

    if not isinstance(data, dict):
        raise ValueError(
            f"{component_name} output must be a JSON object."
        )

    return data


# =========================================================
# 2. QUERY ANALYZER
# =========================================================

class QueryAnalyzer:

    ALLOWED_RESPONSE_MODES = {
        "emotional_support",
        "informational",
        "wisdom_guidance",
        "general_conversation",
        "clarification_needed"
    }

    RESPONSE_MODE_ALIASES = {
        "reflective_guidance": "wisdom_guidance",
        "personal_guidance": "wisdom_guidance",
        "life_guidance": "wisdom_guidance"
    }

    def __init__(self):

        self.client = create_gemini_client()
        self.model_name = GEMINI_MODEL

        print(
            "\n[INITIALIZATION] QueryAnalyzer initialized.",
            flush=True
        )

        print(
            f"[INITIALIZATION] Model: {self.model_name}",
            flush=True
        )

    # =====================================================
    # 3. EXPLICIT WISDOM REQUEST DETECTION
    # =====================================================

    @staticmethod
    def is_explicit_wisdom_request(query):

        normalized = " ".join(
            str(query).casefold().split()
        )

        explicit_patterns = (

            "what does indian wisdom teach",
            "what does indian wisdom say",
            "what do indian scriptures teach",
            "what do indian scriptures say",
            "what do indian texts teach",
            "what do indian texts say",
            "what does indian philosophy teach",
            "what does indian philosophy say",
            "according to indian wisdom",
            "according to indian scriptures",
            "according to indian philosophy",

            "what do the upanishads teach",
            "what does the upanishads teach",
            "what do upanishads teach",

            "what does yoga vasishta teach",
            "what does yoga vasishta say",

            "what does ashtavakra gita teach",
            "what does ashtavakra gita say",

            "what does vidur niti teach",
            "what does vidur niti say",

            "what does the ramayana teach",
            "what does ramayana teach"
        )

        return any(
            pattern in normalized
            for pattern in explicit_patterns
        )

    # =====================================================
    # 4. CONVERSATION HISTORY
    # =====================================================

    @staticmethod
    def format_conversation_history(conversation_history):

        if not isinstance(conversation_history, list):
            return "No previous conversation."

        formatted_messages = []

        for message in conversation_history[-10:]:

            if not isinstance(message, dict):
                continue

            role = str(
                message.get("role", "unknown")
            ).strip()

            content = str(
                message.get("content", "")
            ).strip()

            if content:

                formatted_messages.append(
                    f"{role.upper()}: {content}"
                )

        return "\n".join(formatted_messages) or (
            "No previous conversation."
        )

    # =====================================================
    # 5. NORMALIZE TEXT
    # =====================================================

    @staticmethod
    def normalize_text(value, fallback=""):

        if not isinstance(value, str):
            return fallback

        value = value.strip()

        return value if value else fallback

    # =====================================================
    # 6. NORMALIZE LIST
    # =====================================================

    @staticmethod
    def normalize_list(value):

        if not isinstance(value, list):
            return []

        normalized = []

        for item in value:

            if isinstance(item, str):

                item = item.strip()

                if item:
                    normalized.append(item)

        return normalized

    # =====================================================
    # 7. NORMALIZE ANALYZER OUTPUT
    # =====================================================

    @classmethod
    def normalize_result(cls, result, query):

        if not isinstance(result, dict):

            raise ValueError(
                "Query analyzer returned an invalid result."
            )

        # -------------------------------------------------
        # EXISTING FIELDS
        # -------------------------------------------------

        result["question_type"] = cls.normalize_text(
            result.get("question_type"),
            "unknown"
        )

        result["situation"] = cls.normalize_text(
            result.get("situation"),
            query
        )

        result["emotional_state"] = cls.normalize_list(
            result.get("emotional_state")
        )

        result["possible_themes"] = cls.normalize_list(
            result.get("possible_themes")
        )

        result["user_goal"] = cls.normalize_text(
            result.get("user_goal"),
            "unknown"
        )

        result["resolved_query"] = cls.normalize_text(
            result.get("resolved_query"),
            query
        )

        # -------------------------------------------------
        # SCENARIO UNDERSTANDING FIELDS
        # -------------------------------------------------

        result["main_problem"] = cls.normalize_text(
            result.get("main_problem"),
            result["situation"]
        )

        result["decision_conflict"] = cls.normalize_text(
            result.get("decision_conflict"),
            "Not explicitly identified."
        )

        result["user_needs"] = cls.normalize_list(
            result.get("user_needs")
        )

        result["mentioned_constraints"] = cls.normalize_list(
            result.get("mentioned_constraints")
        )

        result["possible_next_steps"] = cls.normalize_list(
            result.get("possible_next_steps")
        )

        # -------------------------------------------------
        # EMOTIONAL UNDERSTANDING
        # -------------------------------------------------

        result["emotional_context"] = cls.normalize_text(
            result.get("emotional_context"),
            "Not clearly specified."
        )

        result["emotional_intensity"] = cls.normalize_text(
            result.get("emotional_intensity"),
            "unknown"
        ).casefold()

        allowed_intensities = {
            "low",
            "moderate",
            "high",
            "unknown"
        }

        if result["emotional_intensity"] not in allowed_intensities:

            result["emotional_intensity"] = "unknown"

        # -------------------------------------------------
        # RESPONSE MODE
        # -------------------------------------------------

        response_mode = cls.normalize_text(
            result.get("response_mode"),
            "general_conversation"
        ).casefold()

        # Backward compatibility with older response modes.

        response_mode = cls.RESPONSE_MODE_ALIASES.get(
            response_mode,
            response_mode
        )

        if response_mode not in cls.ALLOWED_RESPONSE_MODES:

            response_mode = "general_conversation"

        # -------------------------------------------------
        # DETERMINISTIC WISDOM ROUTING
        # -------------------------------------------------

        explicit_wisdom = cls.is_explicit_wisdom_request(
            query
        )

        if explicit_wisdom:

            response_mode = "wisdom_guidance"

            print(
                "[ROUTING OVERRIDE] Explicit wisdom request detected.",
                flush=True
            )

        result["response_mode"] = response_mode

        result["wisdom_relevant"] = (
            response_mode == "wisdom_guidance"
        )

        # -------------------------------------------------
        # FOLLOW-UP INFORMATION
        # -------------------------------------------------

        is_follow_up = result.get(
            "is_follow_up",
            False
        )

        result["is_follow_up"] = (
            is_follow_up
            if isinstance(is_follow_up, bool)
            else False
        )

        return result

    # =====================================================
    # 8. BUILD ANALYSIS PROMPT
    # =====================================================

    def build_prompt(self, query, history_text):

        return f"""
You are an advanced query-understanding component
of a Wisdom-Grounded AI Mentor.

Your responsibility is to understand the user's question,
situation, emotions, goals and contextual references.

IMPORTANT:

Do NOT answer the user's question.
Do NOT provide advice.
Do NOT generate wisdom teachings.
Only analyze and structure the user's request.

=========================================================
RECENT CONVERSATION
=========================================================

{history_text}

=========================================================
LATEST USER MESSAGE
=========================================================

{query}

=========================================================
TASK 1: UNDERSTAND THE QUESTION
=========================================================

Identify:

1. question_type:
   The general category of the question.

2. situation:
   A concise and faithful description of the situation.

3. main_problem:
   The central problem the user wants help with.

4. decision_conflict:
   The choices, uncertainty or conflict faced by the user.

5. user_goal:
   What the user wants to understand or achieve.

=========================================================
TASK 2: UNDERSTAND EMOTIONS
=========================================================

Identify emotions explicitly expressed or reasonably
indicated by the user's message.

Examples:

- disappointment
- confusion
- frustration
- fear
- loneliness
- uncertainty
- pressure
- sadness
- anger
- hope
- motivation

Rules:

- Do not invent emotions.
- Do not assume an emotion only from the topic.
- Do not diagnose the user.
- If emotions are unclear, return an empty list.
- emotional_context should briefly describe the emotional
  situation using only available information.
- emotional_intensity must be low, moderate, high or unknown.
- Do not exaggerate emotional intensity.

=========================================================
TASK 3: IDENTIFY USER NEEDS
=========================================================

Identify what type of help the user is requesting.

Possible needs:

- emotional_support
- practical_guidance
- decision_support
- conceptual_explanation
- source_based_wisdom
- clarification
- active_listening

Return relevant needs in user_needs.

=========================================================
TASK 4: IDENTIFY SCENARIO DETAILS
=========================================================

Identify:

- possible_themes:
  Relevant broad themes such as perseverance,
  self-understanding, decision-making, anger,
  relationships, responsibility or self-discipline.

- mentioned_constraints:
  Actual limitations mentioned by the user.

- possible_next_steps:
  General areas the user may need help exploring.

IMPORTANT:

Do not invent financial, family, educational,
medical or personal circumstances.

Do not present guesses as facts.

=========================================================
TASK 5: CONTEXTUAL QUERY RESOLUTION
=========================================================

The resolved_query must be a clear standalone version
of the latest user request.

Rules:

- Preserve the user's original intention.
- Resolve references using conversation history.
- Understand "yes", "no", "explain more", "first one",
  "second one" and similar follow-ups.
- Include previous topic only when relevant.
- Never invent an earlier statement.
- Do not mix unrelated topics.
- If the reference cannot be resolved confidently,
  preserve the original message.
- Use clarification_needed when clarification is genuinely
  necessary.

=========================================================
TASK 6: SELECT RESPONSE MODE
=========================================================

Choose exactly one:

1. emotional_support

For users expressing emotions or wanting someone to listen.

2. informational

For factual, educational, historical, literary and
conceptual questions.

3. wisdom_guidance

For personal dilemmas and questions requesting
wisdom-based life guidance.

Also use wisdom_guidance when the user explicitly asks
what Indian wisdom or a supported wisdom text teaches.

4. general_conversation

For greetings and ordinary conversation.

5. clarification_needed

When the user's intention cannot be understood confidently.

IMPORTANT ROUTING RULES:

- Do not force wisdom into unrelated questions.
- Emotional support does not automatically require retrieval.
- Historical questions about scriptures can be informational.
- Questions asking what a scripture teaches should use
  wisdom_guidance.
- Personal dilemmas may use wisdom_guidance when relevant.
- Do not classify every emotional message as wisdom guidance.
- Do not answer the user's question at this stage.

=========================================================
TASK 7: FOLLOW-UP DETECTION
=========================================================

Set is_follow_up to true when the latest message depends
on an earlier conversation.

Otherwise set it to false.

=========================================================
OUTPUT FORMAT
=========================================================

Return ONLY one valid JSON object.

Use this exact structure:

{{
    "question_type": "personal_decision",
    "situation": "Brief situation description",
    "main_problem": "Central problem",
    "decision_conflict": "Decision or uncertainty",
    "emotional_state": [],
    "emotional_context": "Brief emotional context",
    "emotional_intensity": "unknown",
    "possible_themes": [],
    "user_needs": [],
    "mentioned_constraints": [],
    "possible_next_steps": [],
    "user_goal": "User's intended goal",
    "wisdom_relevant": true,
    "response_mode": "wisdom_guidance",
    "resolved_query": "Standalone resolved question",
    "is_follow_up": false
}}

JSON RULES:

- Use double quotes.
- Use valid JSON arrays.
- Escape quotation marks.
- Do not include Markdown fences.
- Do not include text outside JSON.
- Do not invent user details.
"""

    # =====================================================
    # 9. ANALYZE QUERY
    # =====================================================

    def analyze(
        self,
        query: str,
        conversation_history=None
    ):

        query = str(query or "").strip()

        if not query:

            raise ValueError(
                "Cannot analyze an empty user message."
            )

        print(
            "\n[QUERY ANALYSIS] Starting...",
            flush=True
        )

        history_text = self.format_conversation_history(
            conversation_history
        )

        prompt = self.build_prompt(
            query=query,
            history_text=history_text
        )

        interaction = self.client.interactions.create(
            model=self.model_name,
            input=prompt
        )

        response_text = interaction.output_text

        result = parse_json_object(
            response_text,
            "Query analyzer"
        )

        normalized_result = self.normalize_result(
            result,
            query
        )

        print(
            "\n[QUERY ANALYSIS] Completed.",
            flush=True
        )

        print(
            "[QUERY ANALYSIS] Response mode:",
            normalized_result["response_mode"],
            flush=True
        )

        print(
            "[QUERY ANALYSIS] Main problem:",
            normalized_result["main_problem"],
            flush=True
        )

        print(
            "[QUERY ANALYSIS] User goal:",
            normalized_result["user_goal"],
            flush=True
        )

        print(
            "[QUERY ANALYSIS] Emotional state:",
            normalized_result["emotional_state"],
            flush=True
        )

        return normalized_result


# =========================================================
# 10. STANDALONE TEST
# =========================================================

def main():

    analyzer = QueryAnalyzer()

    print("=" * 70)
    print("IMPROVED QUERY ANALYZER TEST")
    print("=" * 70)

    conversation_history = []

    while True:

        query = input(
            "\nEnter your question (exit to quit): "
        ).strip()

        if query.casefold() == "exit":
            break

        if not query:
            continue

        try:

            result = analyzer.analyze(
                query,
                conversation_history
            )

            print("\n" + "=" * 70)
            print("QUERY UNDERSTANDING RESULT")
            print("=" * 70)

            print(
                json.dumps(
                    result,
                    indent=4,
                    ensure_ascii=False
                )
            )

            conversation_history.append({
                "role": "user",
                "content": query
            })

            conversation_history.append({
                "role": "assistant",
                "content": (
                    "The previous question was analyzed. "
                    "No actual mentor response was generated "
                    "during this standalone test."
                )
            })

        except Exception as exc:

            print("\n[ERROR]")

            print(
                f"{type(exc).__name__}: {exc}"
            )


if __name__ == "__main__":
    main()
