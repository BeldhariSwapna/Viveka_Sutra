from pathlib import Path
import json
import re

from src.corpus.chunker import create_chunks_from_pages
from src.corpus.metadata import get_source_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CHUNKS_DIR = PROJECT_ROOT / "data" / "chunks"

PAGE_PATTERN = re.compile(r"===== PAGE (\d+) =====")


def parse_pages(text):

    matches = list(PAGE_PATTERN.finditer(text))

    pages = []

    for i, match in enumerate(matches):

        page_number = int(match.group(1))

        start = match.end()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        page_text = text[start:end].strip()

        if page_text:
            pages.append(
                {
                    "page_number": page_number,
                    "text": page_text
                }
            )

    return pages


def build_chunks():

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = CHUNKS_DIR / "wisdom_chunks.jsonl"

    processed_files = list(PROCESSED_DIR.glob("*.txt"))

    if not processed_files:
        print("No processed files found.")
        return

    total_chunks = 0

    with output_file.open("w", encoding="utf-8") as output:

        for txt_file in processed_files:

            print("=" * 70)
            print(f"Processing: {txt_file.name}")

            text = txt_file.read_text(
                encoding="utf-8"
            )

            source = get_source_metadata(
                txt_file.stem
            )

            pages = parse_pages(text)

            chunks = create_chunks_from_pages(
                pages=pages,
                source_id=source["source_id"],
                source_name=source["source_name"],
                file_name=txt_file.name,
                max_chars=1800,
                overlap_chars=300,
            )

            print(
                f"Pages: {len(pages)} | "
                f"Chunks: {len(chunks)}"
            )

            for chunk in chunks:

                output.write(
                    json.dumps(
                        chunk.to_dict(),
                        ensure_ascii=False
                    )
                    + "\n"
                )

            total_chunks += len(chunks)

    print()
    print("=" * 70)
    print("CHUNKING COMPLETE")
    print("=" * 70)
    print(f"Total chunks: {total_chunks}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    build_chunks()