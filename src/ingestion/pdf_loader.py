from pathlib import Path
import pymupdf


def extract_text_from_pdf(pdf_path: str) -> str:
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    document = pymupdf.open(pdf_path)

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        if text.strip():
            pages.append(
                f"\n===== PAGE {page_number} =====\n{text}"
            )

    document.close()

    return "\n".join(pages)


def get_pdf_text_stats(pdf_path: str) -> dict:
    pdf_path = Path(pdf_path)

    document = pymupdf.open(pdf_path)

    total_pages = len(document)
    pages_with_text = 0
    total_characters = 0

    for page in document:
        text = page.get_text("text").strip()

        if text:
            pages_with_text += 1
            total_characters += len(text)

    document.close()

    return {
        "file": pdf_path.name,
        "total_pages": total_pages,
        "pages_with_text": pages_with_text,
        "pages_without_text": total_pages - pages_with_text,
        "characters": total_characters,
    }