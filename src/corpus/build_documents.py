from pathlib import Path
import json
import re

from src.corpus.document import PageRecord
from src.corpus.metadata import get_source_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"

PAGE_PATTERN = re.compile(r"===== PAGE (\d+) =====")


def parse_pages(text: str):
    """
    Split processed text into page-level records.
    """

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

        if not page_text:
            continue

        pages.append(
            {
                "page_number": page_number,
                "text": page_text,
            }
        )

    return pages


def build_page_records():

    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    output_file = METADATA_DIR / "pages.jsonl"

    processed_files = list(PROCESSED_DIR.glob("*.txt"))

    if not processed_files:
        print(f"No processed files found in: {PROCESSED_DIR}")
        return

    total_pages = 0
    total_sources = 0

    with output_file.open("w", encoding="utf-8") as f:

        for txt_file in processed_files:

            print("=" * 70)
            print(f"Processing: {txt_file.name}")

            text = txt_file.read_text(encoding="utf-8")

            file_stem = txt_file.stem

            source = get_source_metadata(file_stem)

            pages = parse_pages(text)

            print(f"Source: {source['source_name']}")
            print(f"Pages extracted: {len(pages)}")

            for page in pages:

                record = PageRecord(
                    source_id=source["source_id"],
                    source_name=source["source_name"],
                    file_name=txt_file.name,
                    page_number=page["page_number"],
                    text=page["text"],
                )

                f.write(
                    json.dumps(
                        record.to_dict(),
                        ensure_ascii=False
                    )
                    + "\n"
                )

            total_pages += len(pages)
            total_sources += 1

    print()
    print("=" * 70)
    print("CORPUS BUILD COMPLETE")
    print("=" * 70)
    print(f"Sources processed: {total_sources}")
    print(f"Total page records: {total_pages}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    build_page_records()