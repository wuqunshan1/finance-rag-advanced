"""修改前的合并排序和切片方法，只用于和新版对比。"""
from backend.bm25 import tokenize
from backend.chunker import normalize_text
from backend.retrieval import make_result_key


def merge_results(vector_results: list[dict], bm25_results: list[dict]) -> list[dict]:
    merged: dict[str, dict] = {}

    for item in vector_results:
        key = make_result_key(item)
        merged[key] = {
            **item,
            "bm25_score": 0.0,
        }

    for item in bm25_results:
        key = make_result_key(item)
        if key not in merged:
            merged[key] = {
                **item,
                "vector_score": 0.0,
                "vector_distance": None,
            }
        else:
            merged[key]["bm25_score"] = item.get("bm25_score", 0.0)

    return list(merged.values())


def rerank(question: str, results: list[dict]) -> list[dict]:
    if not results:
        return []

    max_bm25 = max(item.get("bm25_score", 0.0) for item in results) or 1.0
    max_vector = max(item.get("vector_score", 0.0) for item in results) or 1.0
    query_terms = set(tokenize(question))

    for item in results:
        vector_score = item.get("vector_score", 0.0) / max_vector
        bm25_score = item.get("bm25_score", 0.0) / max_bm25
        overlap_score = term_overlap(query_terms, item["text"])
        item["rerank_score"] = 0.55 * vector_score + 0.35 * bm25_score + 0.10 * overlap_score

    return sorted(results, key=lambda item: item["rerank_score"], reverse=True)


def term_overlap(query_terms: set[str], text: str) -> float:
    if not query_terms:
        return 0.0
    text_terms = set(tokenize(text))
    return len(query_terms & text_terms) / len(query_terms)


def chunk_pages_old(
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
