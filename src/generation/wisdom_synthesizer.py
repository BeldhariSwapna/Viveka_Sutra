
import json
import time

from src.generation.gemini_client import (
    create_gemini_client,
    GEMINI_MODEL
)

from src.generation.evidence_validator import WisdomEvidenceValidator


class WisdomSynthesizer:

    MAX_PRINCIPLES = 2

    def __init__(self):

        self.client = create_gemini_client()
        self.model_name = GEMINI_MODEL

        self.validator = WisdomEvidenceValidator(
            use_semantic_check=True
        )

        print(
            "\n[INITIALIZATION] WisdomSynthesizer initialized.",
            flush=True
        )

        print(
            f"[INITIALIZATION] Model: {self.model_name}",
            flush=True
        )

    # ======================================================
    # 1. SAFE JSON PARSING
    # ======================================================

    @staticmethod
    def parse_json_object(response_text, component_name):

        text = str(response_text or "").strip()

        if not text:
            raise ValueError(
                f"{component_name} returned an empty response."
            )

        if text.startswith("```"):

            lines = text.splitlines()
            lines = lines[1:] if lines else []

            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]

            text = "\n".join(lines).strip()

        start = text.find("{")

        if start == -1:
            raise ValueError(
                f"{component_name} did not return a JSON object."
            )

        decoder = json.JSONDecoder()

        try:
            result, _ = decoder.raw_decode(text[start:])

        except json.JSONDecodeError:

            result, _ = json.JSONDecoder(
                strict=False
            ).raw_decode(text[start:])

        if not isinstance(result, dict):
            raise ValueError(
                f"{component_name} output must be a JSON object."
            )

        return result

    # ======================================================
    # 2. EMPTY RESULT
    # ======================================================

    @staticmethod
    def empty_result(
        rejected=None,
        evaluation_metrics=None
    ):

        return {
            "wisdom_relevant": False,
            "principles": [],
            "rejected_principles": rejected or [],
            "mentor_response": "",
            "cited_passages": [],
            "source_references": [],
            "evaluation_metrics": evaluation_metrics or {}
        }

    # ======================================================
    # 3. NORMALIZE PRINCIPLES
    # ======================================================

    @staticmethod
    def normalize_principles(principles):

        if not isinstance(principles, list):
            raise ValueError(
                "'principles' must be a list."
            )

        normalized = []

        for item in principles:

            if not isinstance(item, dict):
                raise ValueError(
                    "Every principle must be a JSON object."
                )

            inner = item.get("principle")

            if isinstance(inner, dict):

                principle = dict(inner)

                for key, value in item.items():

                    if key != "principle":
                        principle.setdefault(key, value)

            else:
                principle = dict(item)

            normalized.append(principle)

        return normalized

    # ======================================================
    # 4. PREPARE PASSAGES
    # ======================================================

    @staticmethod
    def prepare_passages(results):

        usable = []

        if not isinstance(results, list):
            return usable

        for result in results:

            if not isinstance(result, dict):
                continue

            if not str(result.get("text", "")).strip():
                continue

            usable.append(result)

        return usable

    # ======================================================
    # 5. BUILD PASSAGE CONTEXT
    # ======================================================

    def build_passage_context(self, results):

        blocks = []

        for i, result in enumerate(results, start=1):

            passage_text = str(
                result.get("text", "")
            ).strip()

            if not passage_text:
                continue

            blocks.append(
                f"""
PASSAGE ID: P{i}
SOURCE: {result.get("source_name", "Unknown")}
PAGES: {result.get("page_start", "?")} - {result.get("page_end", "?")}

PASSAGE TEXT:
{passage_text}
"""
            )

        return "\n".join(blocks)

    # ======================================================
    # 6. BUILD SCENARIO CONTEXT
    # ======================================================

    @staticmethod
    def build_scenario_context(understanding):

        if not isinstance(understanding, dict):
            return {}

        fields = (
            "question_type",
            "situation",
            "main_problem",
            "emotional_state",
            "emotional_context",
            "emotional_intensity",
            "decision_conflict",
            "user_needs",
            "mentioned_constraints",
            "possible_themes",
            "possible_next_steps",
            "user_goal",
            "response_mode",
            "is_follow_up"
        )

        context = {}

        for field in fields:

            value = understanding.get(field)

            if value not in (None, "", [], {}):
                context[field] = value

        return context

    # ======================================================
    # 7. BUILD GENERATION PROMPT
    # ======================================================

    def build_prompt(
        self,
        user_query,
        understanding,
        results
    ):

        wisdom_context = self.build_passage_context(results)

        scenario_context = self.build_scenario_context(
            understanding
        )

        return f"""
You are an evidence-grounded Indian wisdom mentor.

Your task is to understand the user's actual situation,
identify relevant teachings from retrieved passages,
and provide thoughtful, practical and balanced guidance.

USER QUESTION:
{user_query}

QUERY AND SCENARIO UNDERSTANDING:
{json.dumps(scenario_context, ensure_ascii=False)}

RETRIEVED PASSAGES:
{wisdom_context}

========================================================
STRICT SOURCE EVIDENCE RULES
========================================================

1. Retrieved passages are the only source of classical wisdom
   evidence.

2. Every generated principle must be supported by at least
   one retrieved passage.

3. Evidence must be copied verbatim from the passage.

4. Select a short, continuous excerpt.

5. Preserve spelling, punctuation and capitalization.

6. Do not correct OCR errors.

7. Do not combine separate excerpts.

8. Do not paraphrase evidence inside the evidence field.

9. Omit principles that cannot be supported.

10. Never invent sources, pages or passage IDs.

11. Do not turn metaphors into literal claims.

12. Do not invent causes, methods or guarantees.

13. Return no more than TWO principles.

14. Do not select a passage merely because it contains
    similar words. It must genuinely support the teaching.

========================================================
SOURCE TEACHING VS MODERN APPLICATION
========================================================

Keep these concepts separate:

A. PRINCIPLE:
A concise teaching directly supported by the passage.

B. EXPLANATION:
A faithful explanation of what the passage communicates.

C. APPLICATION BOUNDARY:
Explain what the passage does not establish.
Mention important limitations where necessary.

D. MODERN APPLICATION:
Practical suggestions that may help the user today.
Clearly label these as possible modern applications.
Do not falsely attribute modern suggestions to the source.

========================================================
SCENARIO UNDERSTANDING REQUIREMENTS
========================================================

Before writing the response, understand:

1. What exactly happened to the user?
2. What is the user's main problem?
3. What emotions or concerns are involved?
4. Is the user facing a decision or conflict?
5. What kind of help does the user appear to need?

Use the supplied query understanding as guidance.
Do not invent personal details that the user did not provide.

If the query describes a detailed situation, address that
specific situation instead of giving generic motivational advice.

If the query is a simple factual or conceptual question,
do not force a long emotional-support response.

========================================================
MENTOR RESPONSE QUALITY REQUIREMENTS
========================================================

The final response should be natural, empathetic,
relevant and practically useful.

Use the following structure when appropriate:

1. ACKNOWLEDGEMENT

Briefly acknowledge the user's situation or concern.

Do not exaggerate the user's emotions.
Do not use artificial or repetitive sympathy.

2. WISDOM INSIGHT

Explain the accepted source teachings in simple language.

Mention the source name only when supported by an
accepted principle.

Do not claim that a source says something that it does not.

3. PRACTICAL APPLICATION

Give approximately 2 to 4 useful steps when the situation
needs practical guidance.

Make the steps specific to the user's situation.

For example, if the user describes exam disappointment,
possible applications may include:

- Give yourself some time to process the result.
- Review preparation methods and identify gaps.
- Separate factors within your control from factors outside it.
- Consider a realistic next study plan.

These are examples of modern applications, not fixed advice.
Choose steps relevant to the actual question.

4. DECISION SUPPORT

If the user is confused between different choices:

- Explain the available options fairly.
- Mention possible benefits and limitations.
- Suggest factors the user can consider.
- Do not make the decision on the user's behalf.
- Do not pressure the user into one choice.

5. CLOSING

End with a balanced and encouraging thought.

Avoid empty motivational statements and unrealistic promises.

========================================================
IMPORTANT RESPONSE BOUNDARIES
========================================================

1. Do not diagnose the user.

2. Do not assume the user has a mental health condition.

3. Do not blame the user for difficult circumstances.

4. Do not suggest that wisdom means silently tolerating
   mistreatment, unfairness or abuse.

5. Encourage reasonable boundaries when relevant.

6. Do not make major life decisions for the user.

7. Do not guarantee success or a particular outcome.

8. Preserve the user's freedom to decide.

9. Do not force classical wisdom into unrelated questions.

10. Keep the response concise enough to be readable,
    but detailed enough to be genuinely useful.

========================================================
PRINCIPLE FORMAT
========================================================

Each principle must follow this format:

{{
    "principle": "Source-supported teaching.",
    "explanation": "Faithful explanation of the teaching.",
    "application_boundary": "What the passage does not establish.",
    "source": "Exact source name.",
    "pages": "Exact page range.",
    "passage_id": "P1",
    "evidence": "Exact continuous passage excerpt."
}}

========================================================
OUTPUT FORMAT
========================================================

Return ONLY valid JSON:

{{
    "wisdom_relevant": true,
    "principles": [],
    "mentor_response": "Complete mentor response."
}}

If no relevant principles are supported:

{{
    "wisdom_relevant": false,
    "principles": [],
    "mentor_response": ""
}}

Encode line breaks inside JSON strings using \\n.
Do not output Markdown fences or text outside JSON.
"""

    # ======================================================
    # 8. EXTRACT VALIDATION DATA
    # ======================================================

    @staticmethod
    def extract_validation_data(item):

        if not isinstance(item, dict):
            return {}

        validation = item.get("validation")

        if isinstance(validation, dict):
            return validation

        assessment = item.get("assessment")

        if isinstance(assessment, dict):
            return assessment

        return {}

    # ======================================================
    # 9. BUILD EVALUATION METRICS
    # ======================================================

    @classmethod
    def build_evaluation_metrics(
        cls,
        accepted,
        rejected,
        structural_rejections=None,
        response_validation=None
    ):

        accepted = accepted if isinstance(accepted, list) else []
        rejected = rejected if isinstance(rejected, list) else []

        structural_rejections = (
            structural_rejections
            if isinstance(structural_rejections, list)
            else []
        )

        principle_results = []

        support_scores = []
        relevance_scores = []

        total_unsupported_claims = 0

        all_principles = []

        for item in accepted:
            all_principles.append((item, "accepted"))

        for item in rejected:
            all_principles.append((item, "rejected"))

        for index, (item, status) in enumerate(
            all_principles,
            start=1
        ):

            if not isinstance(item, dict):
                continue

            principle_text = item.get("principle", "")

            validation_data = cls.extract_validation_data(item)

            support = validation_data.get("support_score")
            relevance = validation_data.get("relevance_score")

            unsupported = validation_data.get(
                "unsupported_claims", []
            )

            if not isinstance(unsupported, list):
                unsupported = []

            valid_support = (
                isinstance(support, (int, float))
                and not isinstance(support, bool)
                and 0 <= support <= 1
            )

            valid_relevance = (
                isinstance(relevance, (int, float))
                and not isinstance(relevance, bool)
                and 0 <= relevance <= 1
            )

            if valid_support:
                support_scores.append(float(support))

            if valid_relevance:
                relevance_scores.append(float(relevance))

            unsupported_count = len(unsupported)
            total_unsupported_claims += unsupported_count

            principle_results.append({

                "principle_number": index,

                "principle": str(principle_text),

                "source": str(item.get("source", "")),

                "passage_id": str(item.get("passage_id", "")),

                "status": status,

                "rejection_reason": item.get(
                    "reason", ""
                ),

                "support_score": (
                    float(support) if valid_support else None
                ),

                "relevance_score": (
                    float(relevance) if valid_relevance else None
                ),

                "unsupported_claims": unsupported,

                "unsupported_claims_count": unsupported_count
            })

        initial_structural_records = []

        for index, item in enumerate(
            structural_rejections,
            start=1
        ):

            if not isinstance(item, dict):
                continue

            initial_structural_records.append({

                "rejection_number": index,

                "principle": str(
                    item.get("principle", "")
                ),

                "reason": item.get("reason", "")
            })

        average_support = (
            sum(support_scores) / len(support_scores)
            if support_scores else None
        )

        average_relevance = (
            sum(relevance_scores) / len(relevance_scores)
            if relevance_scores else None
        )

        response_validation = (
            response_validation
            if isinstance(response_validation, dict)
            else {}
        )

        response_unsupported = response_validation.get(
            "unsupported_claims", []
        )

        if not isinstance(response_unsupported, list):
            response_unsupported = []

        return {

            "principle_metrics": principle_results,

            "average_support_score": average_support,

            "average_relevance_score": average_relevance,

            "support_evaluation_count": len(support_scores),

            "relevance_evaluation_count": len(relevance_scores),

            "unsupported_claims_count": total_unsupported_claims,

            "accepted_principles_count": len(accepted),

            "rejected_principles_count": len(rejected),

            "initial_structural_rejections_count": len(
                initial_structural_records
            ),

            "initial_structural_rejections": (
                initial_structural_records
            ),

            "support_threshold": (
                WisdomEvidenceValidator.MIN_SUPPORT_SCORE
            ),

            "relevance_threshold": (
                WisdomEvidenceValidator.MIN_RELEVANCE_SCORE
            ),

            "final_response_supported": response_validation.get(
                "supported"
            ),

            "final_response_unsupported_claims": response_unsupported,

            "final_response_unsupported_count": len(
                response_unsupported
            ),

            "source_reference_count": 0
        }

    # ======================================================
    # 10. REPAIR EXACT EVIDENCE ONLY
    # ======================================================

    def repair_evidence(
        self,
        principles,
        passages,
        rejected
    ):

        repairs_needed = []

        for principle in principles:

            for rejection in rejected:

                if not isinstance(rejection, dict):
                    continue

                if (
                    rejection.get("principle")
                    == principle.get("principle")
                    and rejection.get("reason")
                    == "Evidence does not match the passage."
                ):

                    index = self.validator.get_passage_index(
                        principle.get("passage_id", "")
                    )

                    if (
                        index is None
                        or not 0 <= index < len(passages)
                    ):
                        continue

                    repairs_needed.append({
                        "id": len(repairs_needed) + 1,
                        "principle": principle,
                        "passage": passages[index]
                    })

                    break

        if not repairs_needed:
            return principles

        repair_input = [
            {
                "id": item["id"],
                "current_evidence": item["principle"].get(
                    "evidence", ""
                ),
                "passage_text": item["passage"].get(
                    "text", ""
                )
            }
            for item in repairs_needed
        ]

        prompt = f"""
You are an exact-text evidence extraction tool.

For each item, select a short continuous excerpt copied
verbatim from passage_text.

Rules:
- Preserve spelling, punctuation and capitalization.
- Preserve OCR errors.
- Never correct or guess words.
- Never paraphrase.
- Never combine separate excerpts.
- Return only an exact continuous substring.
- Do not modify the principle.
- If no reliable excerpt exists, return an empty string.

INPUT:
{json.dumps(repair_input, ensure_ascii=False)}

Return only JSON:
{{
    "repairs": [
        {{"id": 1, "evidence": "Exact passage excerpt"}}
    ]
}}
"""

        print(
            "\n[EVIDENCE REPAIR] Checking quotation mismatches...",
            flush=True
        )

        try:

            response = self.client.interactions.create(
                model=self.model_name,
                input=prompt
            )

            data = self.parse_json_object(
                response.output_text,
                "Evidence repair"
            )

            repairs = data.get("repairs", [])

            if not isinstance(repairs, list):
                return principles

            repair_map = {}

            for repair in repairs:

                if not isinstance(repair, dict):
                    continue

                repair_id = repair.get("id")
                evidence = repair.get("evidence")

                if (
                    isinstance(repair_id, int)
                    and not isinstance(repair_id, bool)
                    and isinstance(evidence, str)
                ):
                    repair_map[repair_id] = evidence

            repaired_count = 0

            for item in repairs_needed:

                evidence = repair_map.get(item["id"], "")

                if not evidence:
                    continue

                passage_text = self.validator.normalize(
                    item["passage"].get("text", "")
                )

                normalized_evidence = self.validator.normalize(
                    evidence
                )

                if (
                    normalized_evidence
                    and normalized_evidence in passage_text
                ):

                    item["principle"]["evidence"] = evidence
                    repaired_count += 1

            print(
                f"[EVIDENCE REPAIR] Repaired "
                f"{repaired_count}/{len(repairs_needed)} quotations.",
                flush=True
            )

            return principles

        except Exception as exc:

            print(
                f"[EVIDENCE REPAIR] Failed: "
                f"{type(exc).__name__}: {exc}",
                flush=True
            )

            return principles

    # ======================================================
    # 11. GET CITED PASSAGES
    # ======================================================

    @staticmethod
    def get_cited_passages(principles, passages):

        cited = []
        seen = set()

        for principle in principles:

            if not isinstance(principle, dict):
                continue

            passage_id = str(
                principle.get("passage_id", "")
            )

            try:
                index = int(passage_id[1:]) - 1

            except (ValueError, TypeError, IndexError):
                continue

            if not 0 <= index < len(passages):
                continue

            if index in seen:
                continue

            seen.add(index)

            passage = passages[index]

            cited.append({
                "passage_id": passage_id,
                "source": passage.get(
                    "source_name", "Unknown"
                ),
                "pages": (
                    f"{passage.get('page_start', '?')} - "
                    f"{passage.get('page_end', '?')}"
                ),
                "text": passage.get("text", "")
            })

        return cited

    # ======================================================
    # 12. BUILD USER-FACING SOURCE REFERENCES
    # ======================================================

    @staticmethod
    def build_source_references(accepted_principles):

        references = []

        for principle in accepted_principles:

            if not isinstance(principle, dict):
                continue

            references.append({

                "principle": str(
                    principle.get("principle", "")
                ),

                "source": str(
                    principle.get("source", "Unknown")
                ),

                "pages": str(
                    principle.get("pages", "Unknown")
                ),

                "passage_id": str(
                    principle.get("passage_id", "")
                ),

                "evidence": str(
                    principle.get("evidence", "")
                )

            })

        return references

    # ======================================================
    # 13. FINAL RESPONSE VALIDATION PROMPT
    # ======================================================

    def build_response_validation_prompt(
        self,
        user_query,
        mentor_response,
        accepted_principles,
        cited_passages
    ):

        return f"""
You are a strict source-grounding and response-quality evaluator.

USER QUESTION:
{user_query}

VALIDATED PRINCIPLES:
{json.dumps(accepted_principles, ensure_ascii=False)}

CITED SOURCE PASSAGES:
{json.dumps(cited_passages, ensure_ascii=False)}

FINAL MENTOR RESPONSE:
{mentor_response}

VALIDATION RULES:

1. Source-based teachings must be supported by cited passages.

2. A correct quotation does not automatically validate an
   exaggerated interpretation.

3. Clearly labelled modern practical suggestions may be accepted.

4. Do not require modern suggestions to appear word-for-word
   in an ancient passage.

5. Modern suggestions must not be falsely attributed to a source.

6. General empathy does not need classical source evidence.

7. Reject unsupported source-based teachings.

8. Check relevance to the user's actual question.

9. Check whether the response addresses the user's main
   situation rather than giving unrelated generic advice.

10. If the user describes a decision conflict, check whether
    the response fairly discusses the options without deciding
    on the user's behalf.

11. Practical suggestions should be reasonable and relevant.
    They must not contain guarantees or unsupported claims.

12. Do not reject a response merely because it contains
    clearly labelled modern applications.

Return only valid JSON:

{{
    "supported": true,
    "unsupported_claims": [],
    "reason": "The response accurately represents the evidence."
}}
"""

    # ======================================================
    # 14. VALIDATE FINAL RESPONSE
    # ======================================================

    def validate_mentor_response(
        self,
        user_query,
        mentor_response,
        accepted_principles,
        cited_passages
    ):

        print(
            "\n[RESPONSE VALIDATION] Checking final response...",
            flush=True
        )

        if (
            not isinstance(mentor_response, str)
            or not mentor_response.strip()
        ):

            return {
                "supported": False,
                "unsupported_claims": [
                    "Mentor response is empty."
                ],
                "reason": "Empty mentor response."
            }

        prompt = self.build_response_validation_prompt(
            user_query,
            mentor_response,
            accepted_principles,
            cited_passages
        )

        start = time.perf_counter()

        response = self.client.interactions.create(
            model=self.model_name,
            input=prompt
        )

        data = self.parse_json_object(
            response.output_text,
            "Mentor response validation"
        )

        supported = data.get("supported")
        claims = data.get("unsupported_claims")
        reason = data.get("reason", "")

        if not isinstance(supported, bool):
            raise ValueError(
                "Invalid response validation status."
            )

        if not isinstance(claims, list):
            raise ValueError(
                "Invalid unsupported_claims list."
            )

        if not all(isinstance(x, str) for x in claims):
            raise ValueError(
                "Unsupported claims must be strings."
            )

        if supported and claims:
            raise ValueError(
                "Inconsistent response validation output."
            )

        print(
            f"[RESPONSE VALIDATION] Completed in "
            f"{time.perf_counter() - start:.2f} seconds.",
            flush=True
        )

        print(
            f"[RESPONSE VALIDATION] Supported: {supported}",
            flush=True
        )

        return {
            "supported": supported,
            "unsupported_claims": claims,
            "reason": str(reason)
        }

    # ======================================================
    # 15. REGENERATE RESPONSE ONCE
    # ======================================================

    def regenerate_mentor_response(
        self,
        user_query,
        accepted_principles,
        cited_passages,
        previous_response,
        unsupported_claims
    ):

        prompt = f"""
You are an evidence-grounded Indian wisdom mentor.

Rewrite the response to address the user's actual situation.

USER QUESTION:
{user_query}

VALIDATED PRINCIPLES:
{json.dumps(accepted_principles, ensure_ascii=False)}

SOURCE PASSAGES:
{json.dumps(cited_passages, ensure_ascii=False)}

PREVIOUS RESPONSE:
{previous_response}

UNSUPPORTED CLAIMS:
{json.dumps(unsupported_claims, ensure_ascii=False)}

RESPONSE QUALITY REQUIREMENTS:

1. Acknowledge the user's situation briefly and naturally.

2. Explain only validated source teachings.

3. Keep source teachings separate from modern applications.

4. Give approximately 2 to 4 practical steps when useful.

5. Make practical steps specific to the user's situation.

6. If the user faces a decision, explain options and factors
   to consider instead of deciding for the user.

7. Avoid generic motivational statements.

8. Do not introduce additional source teachings.

9. Do not attribute unsupported advice to a source.

10. Clearly label practical suggestions as possible modern
    applications.

11. Do not invent quotations, sources or page numbers.

12. Do not make guarantees or unsupported promises.

13. Do not diagnose the user.

14. Do not blame the user for difficult circumstances.

15. Preserve the user's freedom to decide.

16. Keep the response natural, empathetic and concise.

Return only valid JSON:

{{
    "mentor_response": "Revised complete response."
}}
"""

        print(
            "\n[RESPONSE REPAIR] Regenerating response...",
            flush=True
        )

        response = self.client.interactions.create(
            model=self.model_name,
            input=prompt
        )

        data = self.parse_json_object(
            response.output_text,
            "Mentor response regeneration"
        )

        revised = data.get("mentor_response", "")

        if not isinstance(revised, str) or not revised.strip():
            raise ValueError(
                "Regenerated mentor response is empty."
            )

        return revised.strip()

    # ======================================================
    # 16. MAIN SYNTHESIS PIPELINE
    # ======================================================

    def synthesize(
        self,
        user_query,
        understanding,
        results
    ):

        total_start = time.perf_counter()

        print(
            "\n[WARMUP] UPDATED WISDOM SYNTHESIZER IS RUNNING [WARMUP]",
            flush=True
        )

        print(
            f"[DEBUG] User query: {user_query}",
            flush=True
        )

        print(
            f"[DEBUG] Retrieved passages: "
            f"{len(results) if isinstance(results, list) else 'Invalid'}",
            flush=True
        )

        # STEP 1: PREPARE PASSAGES

        usable_results = self.prepare_passages(results)

        print(
            f"[DEBUG] Usable passages: {len(usable_results)}",
            flush=True
        )

        if not usable_results:
            return self.empty_result()

        # STEP 2: GENERATE

        prompt = self.build_prompt(
            user_query,
            understanding,
            usable_results
        )

        print(
            "\n[COMBINED GENERATION] Gemini request started...",
            flush=True
        )

        generation_start = time.perf_counter()

        interaction = self.client.interactions.create(
            model=self.model_name,
            input=prompt
        )

        print(
            f"[COMBINED GENERATION] Completed in "
            f"{time.perf_counter() - generation_start:.2f} seconds.",
            flush=True
        )

        # STEP 3: PARSE

        data = self.parse_json_object(
            interaction.output_text,
            "Wisdom synthesis"
        )

        mentor_response = data.get("mentor_response", "")

        if not isinstance(mentor_response, str):
            raise ValueError(
                "'mentor_response' must be text."
            )

        if data.get("wisdom_relevant") is not True:

            print(
                "[SYNTHESIS] Gemini marked wisdom as not relevant.",
                flush=True
            )

            return self.empty_result()

        # STEP 4: NORMALIZE

        principles = self.normalize_principles(
            data.get("principles", [])
        )

        principles = principles[:self.MAX_PRINCIPLES]

        print(
            f"[DEBUG] Generated principles: {len(principles)}",
            flush=True
        )

        if not principles:
            return self.empty_result()

        # STEP 5: INITIAL STRUCTURAL VALIDATION

        print(
            "\n[STRUCTURAL VALIDATION] Checking generated principles...",
            flush=True
        )

        _, structural_rejections = (
            self.validator.validate_structure(
                principles,
                usable_results
            )
        )

        print(
            f"[STRUCTURAL VALIDATION] Initially rejected: "
            f"{len(structural_rejections)}",
            flush=True
        )

        # STEP 6: EXACT EVIDENCE REPAIR

        if structural_rejections:

            principles = self.repair_evidence(
                principles=principles,
                passages=usable_results,
                rejected=structural_rejections
            )

        # STEP 7: FULL VALIDATION

        print(
            "\n[WARMUP] CALLING EVIDENCE VALIDATOR [WARMUP]",
            flush=True
        )

        validation_start = time.perf_counter()

        validation = self.validator.validate(
            principles=principles,
            passages=usable_results,
            user_query=user_query
        )

        print(
            f"[SEMANTIC VALIDATION] Completed in "
            f"{time.perf_counter() - validation_start:.2f} seconds.",
            flush=True
        )

        if not isinstance(validation, dict):
            raise ValueError(
                "Evidence validator returned invalid result."
            )

        accepted = validation.get("accepted", [])
        rejected = validation.get("rejected", [])

        if not isinstance(accepted, list):
            raise ValueError("Invalid accepted principles.")

        if not isinstance(rejected, list):
            raise ValueError("Invalid rejected principles.")

        # STEP 8: BUILD PRINCIPLE METRICS

        evaluation_metrics = self.build_evaluation_metrics(
            accepted=accepted,
            rejected=rejected,
            structural_rejections=structural_rejections
        )

        print("\n========== EVALUATION METRICS ==========")

        print(
            "Average Support Score:",
            evaluation_metrics["average_support_score"]
        )

        print(
            "Average Relevance Score:",
            evaluation_metrics["average_relevance_score"]
        )

        print(
            "Unsupported Claims:",
            evaluation_metrics["unsupported_claims_count"]
        )

        print(
            "Semantically Evaluated Principles:",
            evaluation_metrics["support_evaluation_count"]
        )

        print(
            "Accepted Principles:",
            evaluation_metrics["accepted_principles_count"]
        )

        print(
            "Rejected Principles:",
            evaluation_metrics["rejected_principles_count"]
        )

        print(
            "========================================",
            flush=True
        )

        # STEP 9: NO ACCEPTED PRINCIPLES

        if not accepted:

            print(
                "\n[VALIDATION] No principles passed validation.",
                flush=True
            )

            return self.empty_result(
                rejected,
                evaluation_metrics
            )

        # STEP 10: GET CITED PASSAGES

        cited_passages = self.get_cited_passages(
            accepted,
            usable_results
        )

        if not cited_passages:

            print(
                "[VALIDATION] No valid cited passages.",
                flush=True
            )

            return self.empty_result(
                rejected,
                evaluation_metrics
            )

        # STEP 11: BUILD SOURCE REFERENCES

        source_references = self.build_source_references(
            accepted
        )

        evaluation_metrics[
            "source_reference_count"
        ] = len(source_references)

        # STEP 12: VALIDATE COMPLETE RESPONSE

        print(
            "\n[FINAL RESPONSE VALIDATION] Starting...",
            flush=True
        )

        try:

            response_validation = self.validate_mentor_response(
                user_query=user_query,
                mentor_response=mentor_response,
                accepted_principles=accepted,
                cited_passages=cited_passages
            )

        except Exception as exc:

            print(
                "[RESPONSE VALIDATION ERROR]",
                type(exc).__name__,
                str(exc),
                flush=True
            )

            evaluation_metrics[
                "final_response_supported"
            ] = False

            evaluation_metrics[
                "final_response_validation_error"
            ] = str(exc)

            return self.empty_result(
                [
                    {
                        "reason": (
                            "Final mentor response validation failed."
                        )
                    }
                ],
                evaluation_metrics
            )

        # STEP 13: REGENERATE ONCE IF NEEDED

        if not response_validation["supported"]:

            print(
                "\n[RESPONSE VALIDATION] Unsupported claims found.",
                flush=True
            )

            try:

                mentor_response = self.regenerate_mentor_response(
                    user_query=user_query,
                    accepted_principles=accepted,
                    cited_passages=cited_passages,
                    previous_response=mentor_response,
                    unsupported_claims=response_validation[
                        "unsupported_claims"
                    ]
                )

                response_validation = self.validate_mentor_response(
                    user_query=user_query,
                    mentor_response=mentor_response,
                    accepted_principles=accepted,
                    cited_passages=cited_passages
                )

            except Exception as exc:

                print(
                    "[RESPONSE REPAIR] Failed:",
                    type(exc).__name__,
                    str(exc),
                    flush=True
                )

                evaluation_metrics[
                    "final_response_supported"
                ] = False

                evaluation_metrics[
                    "final_response_validation_error"
                ] = str(exc)

                return self.empty_result(
                    [
                        {
                            "reason": (
                                "Regenerated response could not be validated."
                            )
                        }
                    ],
                    evaluation_metrics
                )

        # STEP 14: UPDATE FINAL RESPONSE METRICS

        evaluation_metrics[
            "final_response_supported"
        ] = response_validation["supported"]

        evaluation_metrics[
            "final_response_unsupported_claims"
        ] = response_validation["unsupported_claims"]

        evaluation_metrics[
            "final_response_unsupported_count"
        ] = len(response_validation["unsupported_claims"])

        evaluation_metrics[
            "final_response_validation_reason"
        ] = response_validation.get("reason", "")

        # STEP 15: FINAL FAIL-CLOSED CHECK

        if not response_validation["supported"]:

            print(
                "\n[FINAL VALIDATION] Response remains unsupported.",
                flush=True
            )

            return self.empty_result(
                [
                    {
                        "reason": (
                            "Final mentor response failed "
                            "source-grounding validation."
                        ),
                        "unsupported_claims": (
                            response_validation["unsupported_claims"]
                        )
                    }
                ],
                evaluation_metrics
            )

        # STEP 16: SUCCESSFUL RESULT

        print(
            "\n[FINAL VALIDATION] Accepted principles and "
            "mentor response passed validation.",
            flush=True
        )

        print(
            f"[TOTAL SYNTHESIS] Completed in "
            f"{time.perf_counter() - total_start:.2f} seconds.",
            flush=True
        )

        return {
            "wisdom_relevant": True,
            "principles": accepted,
            "rejected_principles": rejected,
            "mentor_response": mentor_response.strip(),

            # Full passages used for internal/source validation.
            "cited_passages": cited_passages,

            # Compact source details suitable for frontend display.
            "source_references": source_references,

            "evaluation_metrics": evaluation_metrics
        }
