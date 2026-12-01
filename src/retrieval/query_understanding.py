from dataclasses import dataclass, field
from typing import List


@dataclass
class QueryUnderstanding:
    """
    Structured representation of a user's question.
    """

    original_query: str

    question_type: str = "unknown"

    situation: str = ""

    emotional_state: List[str] = field(
        default_factory=list
    )

    possible_themes: List[str] = field(
        default_factory=list
    )

    user_goal: str = ""

    wisdom_relevant: bool = True

    response_mode: str = "reflective"


def create_query_understanding(
    query: str
) -> QueryUnderstanding:

    return QueryUnderstanding(
        original_query=query
    )