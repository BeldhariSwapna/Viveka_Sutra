
import json
import os

from dotenv import load_dotenv
from google import genai


load_dotenv()


class WisdomEvidenceValidator:
    """Validate passage attribution, evidence, and semantic support."""

    REQUIRED_FIELDS = (
        "principle",
        "explanation",
        "application_boundary",
        "source",
        "pages",
        "passage_id",
        "evidence",
    )

    def __init__(self, use_semantic_check=True):
        self.use_semantic_check = use_semantic_check
        self.client = None
        self.model_name = "gemini-3.8-flash"

        if self.use_semantic_check:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY not found in .env")

            self.client = genai.Client(api_key=api_key)

    @staticmethod
    def normalize(text):
        return " ".join(str(text).split()).casefold()

    def validate_structure(self, principles, passages):
        accepted = []
        rejected = []

        for principle in principles:
            if not isinstance(principle, dict):
                rejected.append({
                    "principle": "Invalid principle",
                    "reason": "Principle must be a dictionary."
                })
                continue

            missing = [
                field for field in self.REQUIRED_FIELDS
                if not str(principle.get(field, "")).strip()
            ]

            if missing:
                rejected.append({
                    "principle": principle.get("principle", "Unknown"),
                    "reason": "Missing fields: " + ", ".join(missing)
                })
                continue

            passage_id = principle["passage_id"]

            if not passage_id.startswith("P"):
                rejected.append({
                    "principle": principle["principle"],
                    "reason": "Invalid passage ID."
                })
                continue

            try:
                index = int(passage_id[1:]) - 1
            except ValueError:
                rejected.append({
                    "principle": principle["principle"],
                    "reason": "Invalid passage ID."
                })
                continue

            if not 0 <= index < len(passages):
                rejected.append({
                    "principle": principle["principle"],
                    "reason": "Passage ID is out of range."
                })
                continue

            passage = passages[index]
            passage_text = str(passage.get("text", "")).strip()

            if not passage_text:
                rejected.append({
                    "principle": principle["principle"],
                    "reason": "Cited passage has no text."
                })
                continue

            if principle["source"] != passage.get(
                "source_name", "Unknown"
            ):
                rejected.append({
                    "principle": principle["principle"],
                    "reason": "Source attribution mismatch."
                })
                continue

            expected_pages = (
                f"{passage.get('page_start', '?')} - "
                f"{passage.get('page_end', '?')}"
            )

            allowed_pages = {
                expected_pages,
                str(passage.get("page_start", "?"))
            }

            if str(principle["pages"]).strip() not in allowed_pages:
                rejected.append({
                    "principle": principle["principle"],
                    "reason": "Page attribution mismatch."
                })
                continue

            evidence = self.normalize(principle["evidence"])
            source_text = self.normalize(passage_text)

            if not evidence or evidence not in source_text:
                rejected.append({
                    "principle": principle["principle"],
                    "reason": "Evidence does not match the passage."
                })
                continue

            accepted.append({
                "principle": principle,
                "passage": passage
            })

        return accepted, rejected

    def check_semantic_support(self, user_query, principle, passage):
        """Ask the model to assess support and relevance."""

        prompt = f"""
You are a cautious evaluator for a wisdom-grounded AI mentor.

Evaluate whether a proposed principle is supported by its cited
passage and relevant to the user's question.

USER QUESTION:
{user_query}

SOURCE:
{passage.get("source_name", "Unknown")}

PASSAGE:
{passage.get("text", "")}

PROPOSED PRINCIPLE:
{principle.get("principle", "")}

EXPLANATION:
{principle.get("explanation", "")}

PROPOSED APPLICATION BOUNDARY:
{principle.get("application_boundary", "")}

QUOTED EVIDENCE:
{principle.get("evidence", "")}

Evaluate these independently:

1. support_score: 0 to 1. Does the passage support the principle?
2. relevance_score: 0 to 1. Is the principle relevant to the user's question?
3. unsupported_claims: List material claims in the principle or
   explanation that go beyond what the passage supports.
4. reasoning: Briefly explain the assessment.

Rules:
- A matching quotation alone does not prove the principle.
- Do not treat a plausible interpretation as an explicit teaching.
- Do not infer claims absent from the passage.
- Do not force a connection to the user's situation.
- Be conservative when the passage is ambiguous.
- Scores are estimates, not objective measurements.

Return only valid JSON:
{{
  "support_score": 0.0,
  "relevance_score": 0.0,
  "unsupported_claims": [],
  "reasoning": ""
}}
"""

        response = self.client.interactions.create(
            model=self.model_name,
            input=prompt
        )

        response_text = response.output_text.strip()

        if response_text.startswith("```"):
            response_text = response_text.replace(
                "```json", "", 1
            )
            response_text = response_text.rsplit(
                "```", 1
            )[0].strip()

        result = json.loads(response_text)

        if not isinstance(result, dict):
            raise ValueError("Semantic evaluation must be a JSON object.")

        support = result.get("support_score")
        relevance = result.get("relevance_score")
        claims = result.get("unsupported_claims")

        if (
            isinstance(support, bool)
            or not isinstance(support, (int, float))
            or not 0 <= support <= 1
        ):
            raise ValueError("Invalid semantic support score.")

        if (
            isinstance(relevance, bool)
            or not isinstance(relevance, (int, float))
            or not 0 <= relevance <= 1
        ):
            raise ValueError("Invalid semantic relevance score.")

        if not isinstance(claims, list):
            raise ValueError("unsupported_claims must be a list.")

        if not all(isinstance(item, str) for item in claims):
            raise ValueError("Each unsupported claim must be text.")

        result["support_score"] = float(support)
        result["relevance_score"] = float(relevance)

        return result

    def validate(self, principles, passages, user_query=""):
        structurally_valid, rejected = self.validate_structure(
            principles, passages
        )

        accepted = []

        for item in structurally_valid:
            principle = item["principle"]
            passage = item["passage"]

            # Structural-only mode is useful for offline tests.
            if not self.use_semantic_check:
                accepted.append(principle)
                continue

            try:
                assessment = self.check_semantic_support(
                    user_query=user_query,
                    principle=principle,
                    passage=passage
                )
            except Exception as exc:
                # Fail closed: don't present unverified principles
                # as validated when semantic checking fails.
                rejected.append({
                    "principle": principle["principle"],
                    "reason": (
                        "Semantic validation failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                })
                continue

            principle["validation"] = assessment

            support = assessment["support_score"]
            relevance = assessment["relevance_score"]
            unsupported = assessment["unsupported_claims"]

            if support < 0.75:
                rejected.append({
                    "principle": principle["principle"],
                    "reason": "Insufficient passage support.",
                    "assessment": assessment
                })
                continue

            if relevance < 0.60:
                rejected.append({
                    "principle": principle["principle"],
                    "reason": "Insufficient relevance to the question.",
                    "assessment": assessment
                })
                continue

            if unsupported:
                rejected.append({
                    "principle": principle["principle"],
                    "reason": "Unsupported claims were identified.",
                    "assessment": assessment
                })
                continue

            accepted.append(principle)

        return {
            "accepted": accepted,
            "rejected": rejected,
            "all_valid": len(rejected) == 0,
        }
