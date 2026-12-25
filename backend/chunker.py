def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[dict]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[dict] = []

    for page in pages:
        text = normalize_text(page["text"])
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "id": f'{page["source"]}-p{page["page"]}-{len(chunks)}',
                        "text": chunk_text,
                        "page": page["page"],
                        "source": page["source"],
                    }
                )

            start += chunk_size - overlap

    return chunks
