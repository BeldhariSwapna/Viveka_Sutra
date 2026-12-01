from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class PageRecord:
    """
    Represents one extracted page from a wisdom source.
    """

    source_id: str
    source_name: str
    file_name: str
    page_number: int
    text: str
    section: Optional[str] = None

    def to_dict(self):
        return asdict(self)