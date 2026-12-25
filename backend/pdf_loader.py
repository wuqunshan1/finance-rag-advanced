from pathlib import Path

import fitz


def load_pdf_pages(pdf_path: str | Path) -> list[dict]:
    pdf_path = Path(pdf_path)
    pages: list[dict] = []

    with fitz.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if not text:
                continue

            pages.append(
                {
                    "page": page_number,
                    "text": text,
                    "source": pdf_path.name,
                }
            )

    return pages
