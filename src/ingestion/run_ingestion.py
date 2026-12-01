from pathlib import Path

from pdf_loader import extract_text_from_pdf, get_pdf_text_stats
from preprocess import clean_text


# Find project root automatically
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main():

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = list(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {RAW_DIR}")
        return

    print(f"Found {len(pdf_files)} PDF files\n")

    for pdf_path in pdf_files:

        print("=" * 70)
        print(f"Processing: {pdf_path.name}")

        stats = get_pdf_text_stats(pdf_path)

        print(f"Pages: {stats['total_pages']}")
        print(f"Pages with text: {stats['pages_with_text']}")
        print(f"Pages without text: {stats['pages_without_text']}")
        print(f"Characters: {stats['characters']}")

        if stats["characters"] == 0:
            print("WARNING: This PDF needs OCR.")
            continue

        text = extract_text_from_pdf(pdf_path)
        text = clean_text(text)

        output_file = PROCESSED_DIR / f"{pdf_path.stem}.txt"

        output_file.write_text(
            text,
            encoding="utf-8"
        )

        print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()