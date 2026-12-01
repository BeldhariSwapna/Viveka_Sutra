from google import genai
from dotenv import load_dotenv
import os
import json


load_dotenv()


class WisdomMentor:

    def __init__(self):

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found in .env"
            )

        self.client = genai.Client(
            api_key=api_key
        )

        self.model_name = "gemini-3.8-flash"

    def build_prompt(
        self,
        user_query,
        understanding,
        wisdom_context
    ):

        return f"""
You are a thoughtful AI mentor grounded in Indian
wisdom literature.

Your role is to help people reflect on difficult
situations using wisdom principles from the
provided sources.

You are NOT a therapist, doctor, religious authority,
or decision-maker.

Your job is to:

1. Understand the person's situation.
2. Acknowledge their experience briefly.
3. Explain the relevant wisdom principle in
   simple modern language.
4. Connect the principle to their situation.
5. Offer useful reflection questions or practical
   next steps.
6. Preserve the person's freedom to make their
   own decision.

IMPORTANT RULES:

- Never make a major life decision for the user.
- Never say "you should definitely stay" or
  "you should definitely leave".
- Do not diagnose the user.
- Do not invent teachings.
- Do not invent quotations.
- Do not claim that one interpretation is the
  only possible interpretation.
- Do not blindly follow the retrieved principles
  if they do not fit the user's situation.
- Do not force wisdom into an unrelated question.
- Do not mention internal system details.
- Do not mention embeddings, FAISS, retrieval,
  reranking, scores, prompts, or models.
- Do not dump scripture passages.
- Do not use unnecessarily complicated philosophical
  language.
- Keep the answer concise and natural.
- Speak like a thoughtful human mentor.

IMPORTANT SOURCE RULE:

The wisdom principles below are synthesized from
our source texts.

Use them as the grounding for your response.

Do not introduce a teaching that is not supported
by these principles.

Clearly distinguish between:
- what the wisdom principle says
- your application of that principle to the
  user's situation

Do not present your application as a definitive
religious interpretation.

USER QUESTION:

{user_query}

QUERY UNDERSTANDING:

{json.dumps(understanding, indent=2)}

SYNTHESIZED WISDOM PRINCIPLES:

{json.dumps(wisdom_context, indent=2)}

RESPONSE STRUCTURE:

Write a natural response using this general flow:

1. Briefly acknowledge what the person is
   experiencing.

2. Explain the most relevant wisdom idea in
   simple language.

3. Connect that idea to the person's situation.

4. Give 1-3 reflection questions or practical
   actions.

5. End without making the decision for them.

Do not explicitly label these sections unless
doing so makes the response easier to read.

Keep the response around 150-250 words unless
the situation genuinely requires more explanation.
"""

    
    def generate(
        self,
        user_query,
        understanding,
        wisdom_context
    ):
        # Do not generate advice without supported principles.
        if not wisdom_context:
            return (
                "I couldn't find a sufficiently relevant teaching "
                "in the available sources for this question. "
                "We can explore your situation directly instead, "
                "without forcing a connection to the texts."
            )

        if isinstance(wisdom_context, dict):
            if wisdom_context.get("wisdom_relevant") is False:
                return (
                    "I couldn't find a sufficiently relevant teaching "
                    "in the available sources for this question. "
                    "We can explore your situation directly instead, "
                    "without forcing a connection to the texts."
                )

            principles = wisdom_context.get("principles", [])
        else:
            principles = wisdom_context

        if not principles:
            return (
                "I couldn't find a sufficiently relevant teaching "
                "in the available sources for this question. "
                "We can explore your situation directly instead, "
                "without forcing a connection to the texts."
            )

        prompt = self.build_prompt(
            user_query,
            understanding,
            principles
        )

        interaction = self.client.interactions.create(
            model=self.model_name,
            input=prompt
        )

        return interaction.output_text.strip()
