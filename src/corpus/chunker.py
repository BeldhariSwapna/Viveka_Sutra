from dataclasses import dataclass, asdict
from typing import List
import re


@dataclass
class TextChunk:
    chunk_id: str
    source_id: str
    source_name: str
    file_name: str
    page_start: int
    page_end: int
    text: str
    content_type: str = "text"

    def to_dict(self):
        return asdict(self)


def split_into_paragraphs(text: str) -> List[str]:
    """
    Split text into paragraphs while removing excessive whitespace.
    """

    paragraphs = re.split(r"\n\s*\n", text)

    cleaned = []

    for paragraph in paragraphs:

        paragraph = re.sub(r"\s+", " ", paragraph).strip()

        if paragraph:
            cleaned.append(paragraph)

    return cleaned


def create_chunks_from_pages(
    pages,
    source_id,
    source_name,
    file_name,
    max_chars=1800,
    overlap_chars=300
):
    """
    Create chunks from page records.

    Chunks try to preserve paragraph boundaries.
    Page information is retained for source attribution.
    """

    chunks = []

    current_text = []
    current_pages = []
    current_length = 0

    chunk_number = 1

    for page in pages:

        page_number = page["page_number"]
        page_text = page["text"]

        paragraphs = split_into_paragraphs(page_text)

        for paragraph in paragraphs:

            paragraph_length = len(paragraph)

            # If adding this paragraph exceeds the chunk size,
            # save the current chunk first.
            if (
                current_text
                and current_length + paragraph_length > max_chars
            ):

                chunk_text = " ".join(current_text).strip()

                chunk_id = (
                    f"{source_id}_"
                    f"{current_pages[0]}_"
                    f"{current_pages[-1]}_"
                    f"{chunk_number}"
                )

                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        source_id=source_id,
                        source_name=source_name,
                        file_name=file_name,
                        page_start=current_pages[0],
                        page_end=current_pages[-1],
                        text=chunk_text,
                    )
                )

                chunk_number += 1

                # Create overlap from the end of the previous chunk.
                overlap_text = chunk_text[-overlap_chars:]

                current_text = [overlap_text]
                current_pages = [page_number]
                current_length = len(overlap_text)

            current_text.append(paragraph)
            current_pages.append(page_number)
            current_length += paragraph_length

    # Save remaining text.
    if current_text:

        chunk_text = " ".join(current_text).strip()

        chunk_id = (
            f"{source_id}_"
            f"{current_pages[0]}_"
            f"{current_pages[-1]}_"
            f"{chunk_number}"
        )

        chunks.append(
            TextChunk(
                chunk_id=chunk_id,
                source_id=source_id,
                source_name=source_name,
                file_name=file_name,
                page_start=current_pages[0],
                page_end=current_pages[-1],
                text=chunk_text,
            )
        )

    return chunks